#!/usr/bin/env python3
"""Create a topology-aware 2D VMR map from 3D VMTK centerlines (.vtk/.vtp).

Outputs (to --out):
  artery_map.npz       : lumen_mask[H,W], edge_masks[E,H,W], clearance_mm[H,W],
                         pixel_size_mm, origin_xmin_ymax_mm
  artery_graph.json    : directed inlet->outlet branch graph with 3D and 2D geometry
  artery_map_preview.png
  build_report.txt

The global lumen mask is for *display only*. Use edge_masks + artery_graph.json
and a branch-aware motion checker (see src/simulator/geometry.py) for navigation.

Usage (from data/):
  python build_artery_maps.py raw/0028/centerlines.vtk raw/0028/quantification.tsv --out processed/0028

Units follow the input files: the VMR models are in centimetres, although
variables and keys are suffixed `_mm`.

Topology is constructed by matching TSV branch intervals against the VTK paths
when ALL rows validate. If incompatible, --graph-source auto reconstructs an
INFERRED rooted graph by grouping common 3D prefixes of full inlet->outlet
paths, and makes that fallback highly visible in the QA report. Inspect the
fallback graph before claiming anatomically validated connectivity.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import vtk
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import distance_transform_edt, label
from scipy.spatial.distance import pdist
from vtk.util.numpy_support import vtk_to_numpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def safe_json(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, np.ndarray):
        return [safe_json(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]
    return value


def read_polydata(path: Path):
    if path.suffix.lower() == ".vtp":
        reader = vtk.vtkXMLPolyDataReader()
    elif path.suffix.lower() == ".vtk":
        reader = vtk.vtkPolyDataReader()
    else:
        raise ValueError("Centerline input must end in .vtk or .vtp")
    reader.SetFileName(str(path))
    reader.Update()
    poly = reader.GetOutput()
    if poly is None or poly.GetNumberOfLines() == 0 or poly.GetNumberOfPoints() == 0:
        raise ValueError("No line cells in centerline file.")
    rad_array = poly.GetPointData().GetArray("Radius")
    if rad_array is None:
        raise ValueError("Point data 'Radius' missing. Export centerlines with VMTK Radius.")
    points = vtk_to_numpy(poly.GetPoints().GetData()).astype(float)
    radii = vtk_to_numpy(rad_array).reshape(-1).astype(float)
    if len(radii) != len(points) or np.any(~np.isfinite(radii)) or np.any(radii <= 0):
        raise ValueError("Radius array has invalid or nonpositive values.")
    paths = []
    for cell_id in range(poly.GetNumberOfCells()):
        cell = poly.GetCell(cell_id)
        if cell.GetCellType() not in (vtk.VTK_LINE, vtk.VTK_POLY_LINE):
            continue
        idx = np.array([cell.GetPointId(j) for j in range(cell.GetNumberOfPoints())], dtype=int)
        if len(idx) < 2:
            continue
        line = points[idx]
        length = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
        if length > 1e-6:
            paths.append(dict(source_cell_id=cell_id, points=line, radii=radii[idx]))
    if not paths:
        raise ValueError("No non-degenerate centerline polylines.")
    space = "LPS"  # Slicer convention; override explicitly if not declared.
    arr = poly.GetFieldData().GetAbstractArray("SPACE")
    if arr is not None and arr.GetNumberOfValues():
        space = arr.GetVariantValue(0).ToString().upper()
    if space not in ("RAS", "LPS"):
        raise ValueError(f"Unsupported centerline coordinate frame {space}.")
    return paths, space


def read_tsv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f, delimiter="\t"))
    if not records:
        raise ValueError("TSV is empty")
    needed = ("StartPointPosition_R", "StartPointPosition_A", "StartPointPosition_S",
              "EndPointPosition_R", "EndPointPosition_A", "EndPointPosition_S", "Length")
    absent = [x for x in needed if x not in records[0]]
    if absent:
        raise ValueError(f"Quantification TSV missing columns: {absent}")
    rows = []
    for k, record in enumerate(records):
        rows.append(dict(
            cell_id=str(record.get("CellId", k)),
            start_ras=np.array([float(record[f"StartPointPosition_{a}"]) for a in "RAS"]),
            end_ras=np.array([float(record[f"EndPointPosition_{a}"]) for a in "RAS"]),
            length_mm=float(record["Length"]),
            mean_radius_mm=float(record.get("Radius", "nan")),
        ))
    return rows


def cumulative_arc(points):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])


def sample_arc(points, radii, arcs):
    c = cumulative_arc(points)
    if np.any(np.diff(c) <= 1e-10):
        keep = np.concatenate([[True], np.diff(c) > 1e-10])
        c, points, radii = c[keep], points[keep], radii[keep]
    if len(c) < 2:
        raise ValueError("Degenerate centerline, even after removing repeated points")
    if np.ndim(arcs) == 0:
        arcs = np.array([arcs])
    a = np.clip(np.asarray(arcs, dtype=float), 0, c[-1])
    return np.column_stack([np.interp(a, c, points[:, j]) for j in range(points.shape[1])]), np.interp(a, c, radii)


def match_point_to_line(point, line):
    delta = np.diff(line, axis=0)
    dd = np.maximum(np.einsum("ij,ij->i", delta, delta), 1e-15)
    t = np.clip(np.einsum("ij,ij->i", point - line[:-1], delta) / dd, 0, 1)
    foot = line[:-1] + t[:, None] * delta
    d = np.linalg.norm(foot - point, axis=1)
    k = int(np.argmin(d))
    return float(d[k]), float(cumulative_arc(line)[k] + t[k] * np.sqrt(dd[k]))


def try_tsv_branches(paths, rows, space, endpoint_tol, length_tol):
    flip = np.array([-1.0, -1.0, 1.0]) if space == "LPS" else np.ones(3)
    branches, errors = [], []
    for row in rows:
        start, end = row["start_ras"] * flip, row["end_ras"] * flip
        options = []
        for path in paths:
            d0, a = match_point_to_line(start, path["points"])
            d1, b = match_point_to_line(end, path["points"])
            length_err = abs(abs(b - a) - row["length_mm"])
            if max(d0, d1) <= endpoint_tol and length_err <= length_tol and abs(b-a) > 1e-5:
                options.append((d0 + d1 + length_err, path, a, b, d0, d1, length_err))
        if not options:
            errors.append(f"CellId {row['cell_id']}: no path matches endpoints/length at tolerances ")
            continue
        _, path, a, b, d0, d1, de = min(options, key=lambda item: item[0])
        length = abs(b-a)
        pts_s = np.linspace(a, b, max(2, int(np.ceil(length/0.10))+1))
        pts, rad = sample_arc(path["points"], path["radii"], pts_s)
        # Anchor at table bifurcation coordinates only if already within tolerance.
        pts[0], pts[-1] = start, end
        branches.append(dict(points=pts, radii=rad, source_cell_ids=[path["source_cell_id"]],
                             tsv_cell_id=row["cell_id"], match_errors_mm=[d0, d1, de]))
    return branches, errors


def build_tsv_graph(branches, node_tol=0.08):
    nodes = []
    def merge_node(p):
        for i, q in enumerate(nodes):
            if np.linalg.norm(p-q) <= node_tol:
                return i
        nodes.append(p.copy())
        return len(nodes)-1
    edges = []
    for b in branches:
        a, z = merge_node(b["points"][0]), merge_node(b["points"][-1])
        edges.append(dict(b, source=a, target=z))
    indeg = [0]*len(nodes)
    outdeg = [0]*len(nodes)
    adjacency = [[] for _ in nodes]
    for e in edges:
        indeg[e["target"]] += 1
        outdeg[e["source"]] += 1
        adjacency[e["source"]].append(e["target"])
    roots = [i for i in range(len(nodes)) if indeg[i] == 0 and outdeg[i] > 0]
    if len(roots) != 1:
        raise ValueError(f"TSV edges yielded {len(roots)} roots, not a single rooted tree")
    seen = set()
    stack = roots.copy()
    while stack:
        a = stack.pop()
        if a not in seen:
            seen.add(a)
            stack.extend(adjacency[a])
    if len(seen) != len(nodes) or len(edges) != len(nodes)-1:
        raise ValueError("TSV graph is disconnected or cyclic, not a rooted tree")
    return np.asarray(nodes), edges, roots[0]


def orient_full_paths(paths, endpoint_tol):
    n = len(paths)
    if n == 1:
        return paths, 0.0
    starts = np.array([p["points"][0] for p in paths]); ends = np.array([p["points"][-1] for p in paths])
    def shared_median(points):
        # A connected cluster of path endpoints should represent the inlet.
        votes = [int(np.sum(np.linalg.norm(points - p, axis=1) < endpoint_tol)) for p in points]
        return max(votes)
    n_start, n_end = shared_median(starts), shared_median(ends)
    flip = n_end > n_start
    if max(n_start, n_end) < n:
        raise ValueError("VTK paths do not share one 3D inlet endpoint within tolerance. "
                         "Export full inlet-to-outlet centerlines, or supply a fully matching TSV.")
    new = []
    for p in paths:
        pts = p["points"][::-1].copy() if flip else p["points"].copy()
        radii = p["radii"][::-1].copy() if flip else p["radii"].copy()
        new.append(dict(p, points=pts, radii=radii))
    spread = float(np.max(np.linalg.norm(np.array([p["points"][0] for p in new]) -
                                         np.mean([p["points"][0] for p in new], axis=0), axis=1)))
    return new, spread


def infer_prefix_tree(paths, split_tol_mm=0.4, sample_step_mm=0.15):
    """Infer shared 3D proximal trunks from root-to-leaf paths.

    Paths are sampled at equal physical arc distance. Group membership is
    *monotonically refined* as paths diverge; paths may never reconnect because
    they become visually close again. Thus two projected branches do not become
    connected merely by overlapping in 2D.
    """
    lengths = np.array([cumulative_arc(p["points"])[-1] for p in paths])
    nodes = [np.mean([p["points"][0] for p in paths], axis=0)]
    edges = []
    min_edge = sample_step_mm
    def interpolate(indices, s):
        pts, rad = [], []
        for i in indices:
            p, r = sample_arc(paths[i]["points"], paths[i]["radii"], np.array([s]))
            pts.append(p[0]); rad.append(r[0])
        return np.mean(pts, axis=0), float(np.mean(rad))

    def split_groups(indices, s):
        if len(indices) <= 1:
            return [indices]
        positions = np.array([interpolate([i], s)[0] for i in indices])
        distances = pdist(positions)
        if np.max(distances) <= split_tol_mm:
            return [indices]
        labels = fcluster(linkage(distances, method="complete"), t=split_tol_mm, criterion="distance")
        groups = []
        for lab in np.unique(labels):
            groups.append([idx for idx, label_ in zip(indices, labels) if label_ == lab])
        return sorted(groups, key=lambda g: g[0])

    def add_edge(parent, terminal_point, indices, start_s, finish_s):
        if finish_s-start_s < 1e-5:
            return parent
        sample_s = np.linspace(start_s, finish_s, max(2, int(np.ceil((finish_s-start_s)/sample_step_mm))+1))
        points, rad = [], []
        for s in sample_s:
            pt, r = interpolate(indices, s)
            points.append(pt); rad.append(r)
        points[0] = nodes[parent].copy()
        points[-1] = terminal_point.copy()
        target = len(nodes)
        nodes.append(terminal_point.copy())
        edges.append(dict(points=np.asarray(points), radii=np.array(rad), source=parent, target=target,
                          source_cell_ids=sorted({int(paths[i]["source_cell_id"]) for i in indices}),
                          tsv_cell_id=None))
        return target

    def visit(indices, parent, start_s, depth=0):
        if depth > 2 * len(paths) + 5:
            raise ValueError("Unexpected recursion in route-prefix inference")
        common_end = float(min(lengths[i] for i in indices))
        if common_end < start_s + min_edge:
            return
        split = None
        q = start_s + max(2*sample_step_mm, min_edge)
        while q + 3*sample_step_mm < common_end:
            groups = split_groups(indices, q)
            if len(groups) > 1:
                stable = all([split_groups(indices, q + j*sample_step_mm) == groups for j in (1,2,3)])
                if stable:
                    # Connection point is the last shared location just before
                    # 3D route groups are stably separated.
                    split = (max(start_s + min_edge, q-sample_step_mm), groups)
                    break
            q += sample_step_mm
        if split is not None:
            stop, groups = split
            junction, _ = interpolate(indices, stop)
            node = add_edge(parent, junction, indices, start_s, stop)
            for child in groups:
                visit(child, node, stop, depth+1)
        else:
            endpoint, _ = interpolate(indices, common_end)
            node = add_edge(parent, endpoint, indices, start_s, common_end)
            remaining = [i for i in indices if lengths[i] > common_end+sample_step_mm]
            if remaining:
                visit(remaining, node, common_end, depth+1)

    visit(list(range(len(paths))), 0, 0.0)
    if not edges:
        raise ValueError("No edges inferred from 3D paths")
    # Normalize and prune any unusable near-zero segments.
    return np.asarray(nodes), edges, 0


def sample_sparse_edge(edge, step_mm=0.8):
    total = cumulative_arc(edge["points"])[-1]
    s = np.linspace(0.0, total, max(2, int(np.ceil(total/step_mm))+1))
    return sample_arc(edge["points"], edge["radii"], s)


def choose_projection(nodes, edges, search_count=96, seed=77):
    pts = np.concatenate([e["points"] for e in edges])
    origin = np.mean(pts, axis=0)
    _, _, vt = np.linalg.svd(pts-origin, full_matrices=False)
    longitudinal = vt[0]
    base = vt[2]
    sampled = [sample_sparse_edge(e) for e in edges]
    pairs = []
    for i in range(len(edges)):
        for j in range(i):
            # Even branches incident at a true node may cross AGAIN far from that
            # node after projection; include their 3D-separated samples in scoring.
            pa, ra = sampled[i]; pb, rb = sampled[j]
            delta = (pa[:, None, :] - pb[None, :, :]).reshape(-1,3)
            radius = (ra[:,None]+rb[None,:]).ravel()
            d3sq = np.einsum("ij,ij->i", delta, delta)
            separate = d3sq > (radius+0.1)**2
            if np.any(separate):
                pairs.append((i, j, delta[separate], d3sq[separate], radius[separate]))
    rng = np.random.default_rng(seed)
    normals = [base]
    for _ in range(search_count):
        n = rng.standard_normal(3); n /= np.linalg.norm(n)
        if abs(float(n @ base)) >= .45:
            normals.append(n)
    def score(normal):
        count = 0; depth = 0.0
        for _, _, delta, d3sq, rad in pairs:
            project_distance = np.sqrt(np.maximum(d3sq-(delta @ normal)**2,0))
            min_gap = float(np.min(project_distance-rad))
            if min_gap < 0:
                count += 1; depth += -min_gap
        projected_fraction = 0.0; full = 0.0
        for edge in edges:
            delta = np.diff(edge["points"], axis=0)
            total3 = np.linalg.norm(delta,axis=1)
            full += float(total3.sum())
            projected_fraction += float(np.sqrt(np.maximum(total3**2-(delta @ normal)**2,0)).sum())
        return count, round(depth, 5), -projected_fraction/max(full,1e-12)
    best = min(normals, key=score)
    # Use PCA's first axis, but oriented as superior (z) upward if possible.
    y = longitudinal-(longitudinal @ best)*best
    y /= np.linalg.norm(y)
    if y[2] < 0: y *= -1
    x = np.cross(y,best); x /= np.linalg.norm(x)
    overlap_details = []
    for i,j,delta,d3sq,rad in pairs:
        d2 = np.sqrt(np.maximum(d3sq-(delta @ best)**2,0))
        gap = d2-rad
        k = int(np.argmin(gap))
        if gap[k] < 0:
            overlap_details.append(dict(edge_a=i,edge_b=j,minimum_gap_mm=float(gap[k])))
    return origin, x, y, best, score(best), overlap_details


def project(p, origin, x, y):
    return np.column_stack(((p-origin) @ x, (p-origin) @ y))


def rasterize(edges, origin, x, y, pixel, margin=1.0):
    projected = []
    for e in edges:
        xy = project(e["points"], origin, x, y)
        # Preserve 3D radii while densely sampling projected arc.
        s = cumulative_arc(xy)
        dense_s = np.linspace(0.0,s[-1],max(2,int(np.ceil(s[-1]/(0.40*pixel)))+1))
        dense_xy, dense_r = sample_arc(xy,e["radii"],dense_s)
        e["points_2d_mm"] = xy
        projected.append((dense_xy,dense_r))
    allxy = np.concatenate([v for v,_ in projected]); allr=np.concatenate([r for _,r in projected])
    xmin = float(np.min(allxy[:,0]-allr)-margin)
    xmax = float(np.max(allxy[:,0]+allr)+margin)
    ymin = float(np.min(allxy[:,1]-allr)-margin)
    ymax = float(np.max(allxy[:,1]+allr)+margin)
    W = int(math.ceil((xmax-xmin)/pixel))+1
    H = int(math.ceil((ymax-ymin)/pixel))+1
    if W*H*len(edges) > 80_000_000:
        raise ValueError("Raster too large for per-edge masks. Increase --resolution-mm.")
    masks = np.zeros((len(edges),H,W),dtype=np.uint8)
    for i, (xy,rr) in enumerate(projected):
        cols = np.rint((xy[:,0]-xmin)/pixel).astype(int)
        rows = np.rint((ymax-xy[:,1])/pixel).astype(int)
        radius_px = np.ceil(rr/pixel).astype(int)
        for cx,cy,r in zip(cols,rows,radius_px):
            r = max(1,int(r))
            xa,xb=max(0,cx-r),min(W,cx+r+1)
            ya,yb=max(0,cy-r),min(H,cy+r+1)
            yy,xx=np.ogrid[ya-cy:yb-cy,xa-cx:xb-cx]
            masks[i,ya:yb,xa:xb] |= ((xx*xx+yy*yy)<=r*r).astype(np.uint8)
    global_mask = np.any(masks,axis=0).astype(np.uint8)
    clearance = (np.maximum(distance_transform_edt(global_mask)-0.5,0)*pixel).astype(np.float32)
    _,components=label(global_mask,structure=np.ones((3,3),dtype=np.uint8))
    return global_mask,masks,clearance,np.array([xmin,ymax]),int(components)


def validate_tree(nodes, edges, root):
    indeg = [0]*len(nodes)
    outdeg = [0]*len(nodes)
    adjacency=[[] for _ in nodes]
    for e in edges:
        a=int(e["source"]); b=int(e["target"])
        if a==b:raise ValueError("Graph self-loop")
        indeg[b]+=1; outdeg[a]+=1; adjacency[a].append(b)
    if len(edges)!=len(nodes)-1: raise ValueError("Inferred graph is not a tree")
    if sum(d==0 for d in indeg)!=1 or indeg[root]!=0:
        raise ValueError("Graph has multiple inlets")
    seen=set(); stack=[root]
    while stack:
        v=stack.pop()
        if v not in seen: seen.add(v);stack.extend(adjacency[v])
    if len(seen)!=len(nodes):raise ValueError("Not all graph nodes reachable from inlet")
    return indeg,outdeg


def export(out_dir, source_path, tsv_path, space, method, notes, nodes, edges, root,
           origin, x,y,normal, projection_score, projection_overlaps,
           mask, edge_masks, clearance, raster_origin, pixel, components):
    out_dir.mkdir(parents=True,exist_ok=True)
    indeg,outdeg=validate_tree(nodes,edges,root)
    xy_nodes=project(nodes,origin,x,y)
    outlets=[i for i in range(len(nodes)) if outdeg[i]==0]
    node_info=[]
    for n,p in enumerate(nodes):
        incident=[i for i,e in enumerate(edges) if n in (e["source"],e["target"])]
        adjacent_radii=[]
        for i in incident:
            e=edges[i]
            adjacent_radii.append(e["radii"][0] if e["source"]==n else e["radii"][-1])
        gate_radius=float(min(0.8,max(0.25,0.6*min(adjacent_radii)))) if adjacent_radii else 0.25
        node_info.append(dict(id=n, xyz_3d_mm=p.tolist(),xy_2d_mm=xy_nodes[n].tolist(),
                              gate_radius_mm=gate_radius, in_degree=indeg[n],out_degree=outdeg[n],
                              incident_edge_ids=incident,
                              role="inlet" if n==root else "outlet" if n in outlets else "junction"))
    edge_info=[]
    for i,e in enumerate(edges):
        edge_info.append(dict(id=i,source_node=int(e["source"]),target_node=int(e["target"]),
                              source_vtk_cell_ids=e.get("source_cell_ids",[]),tsv_cell_id=e.get("tsv_cell_id"),
                              length_3d_mm=float(cumulative_arc(e["points"])[-1]),
                              length_projected_mm=float(cumulative_arc(e["points_2d_mm"])[-1]),
                              points_3d_mm=e["points"].tolist(),points_2d_mm=e["points_2d_mm"].tolist(),
                              radii_mm=e["radii"].tolist()))
    overlapping=[]
    for i in range(len(edges)):
        for j in range(i):
            common_nodes=set((edges[i]["source"],edges[i]["target"])) & set((edges[j]["source"],edges[j]["target"]))
            yy,xx=np.where(edge_masks[i] & edge_masks[j])
            if len(xx)==0:
                continue
            # At a shared graph node only a small junction gateway is allowed.
            # Any further projected overlap is unsafe even for incident edges.
            invalid=np.ones(len(xx),dtype=bool)
            for n in common_nodes:
                nxy=xy_nodes[n]
                r=node_info[n]["gate_radius_mm"]
                dist2=(raster_origin[0]+xx*pixel-nxy[0])**2+(raster_origin[1]-yy*pixel-nxy[1])**2
                invalid &= dist2>(r+pixel/2)**2
            bad=int(invalid.sum())
            if bad:
                overlapping.append(dict(edge_a=i,edge_b=j,forbidden_overlap_pixels=bad,
                                        total_overlap_pixels=int(len(xx)),
                                        shared_node_ids=sorted(int(n) for n in common_nodes),
                                        reason="2D overlap outside any authorized shared 3D junction gate"))
    graph=dict(schema_version=1, source_centerlines=str(source_path.name),source_quantification=str(tsv_path.name),
               coordinate_space=space, graph_method=method, graph_warnings=notes,
               coordinate_convention="2D x right, y up; numpy row increases downward; all units mm",
               projection=dict(origin_3d_mm=origin.tolist(),x_axis_3d=x.tolist(),y_axis_3d=y.tolist(),
                               normal_3d=normal.tolist(),score=projection_score,
                               search_overlaps=projection_overlaps),
               raster=dict(filename="artery_map.npz",pixel_size_mm=pixel,
                           origin_xmin_ymax_mm=raster_origin.tolist(),shape_rows_cols=list(mask.shape)),
               root_node=root,outlet_nodes=outlets,nodes=node_info,edges=edge_info,
               forbidden_mask_overlap_pairs=overlapping,
               warning="DO NOT navigate on global lumen_mask alone; enforce edge_masks and node-gated graph changes")
    (out_dir/"artery_graph.json").write_text(json.dumps(safe_json(graph),indent=2,allow_nan=False),encoding="utf-8")
    np.savez_compressed(out_dir/"artery_map.npz",lumen_mask=mask,edge_masks=edge_masks,
                        clearance_mm=clearance,pixel_size_mm=np.float64(pixel),
                        origin_xmin_ymax_mm=raster_origin,
                        projection_origin_3d_mm=origin,projection_x_axis_3d=x,
                        projection_y_axis_3d=y,projection_normal_3d=normal)
    fig,ax=plt.subplots(figsize=(9,11)); H,W=mask.shape
    extent=[raster_origin[0]-pixel/2,raster_origin[0]+(W-0.5)*pixel,
            raster_origin[1]-(H-0.5)*pixel,raster_origin[1]+pixel/2]
    ax.imshow(mask,origin="upper",extent=extent,cmap=matplotlib.colors.ListedColormap(["#f7f8fa","#b5ded9"]))
    colors=plt.cm.turbo(np.linspace(0.05,0.9,max(len(edges),2)))
    for i,e in enumerate(edges):
        xy=e["points_2d_mm"]
        ax.plot(xy[:,0],xy[:,1],color=colors[i],lw=1.6)
        mid=xy[len(xy)//2]
        ax.text(mid[0],mid[1],str(i),fontsize=7,bbox=dict(facecolor="white",alpha=.75,edgecolor="none"))
    for n,node in enumerate(node_info):
        point=node["xy_2d_mm"]
        col="green" if n==root else "crimson" if n in outlets else "black"
        ax.plot(point[0],point[1],marker="o",ms=4,color=col)
    ax.set_aspect("equal");ax.set_xlabel("Projected x (mm)");ax.set_ylabel("Projected y (mm)")
    ax.set_title(f"Topology-aware vascular map ({method})\n{len(edges)} edges, {len(outlets)} outlets")
    fig.tight_layout();fig.savefig(out_dir/"artery_map_preview.png",dpi=160);plt.close(fig)
    lines=[f"Input centerlines: {source_path}",f"Input TSV: {tsv_path}",
           f"Graph source: {method}",f"Nodes: {len(nodes)}, edges: {len(edges)}, outlets: {len(outlets)}",
           f"Mask: {mask.shape}, resolution: {pixel} mm/px, components in 2D union: {components}",
           f"Forbidden 2D overlap pairs (including distant recrossings): {len(overlapping)}",
           f"PCA/optimized projection sampled false overlaps: {projection_score[0]}",
           "ALWAYS validate anatomical branch segmentation against a 3D Slicer rendering.",
           "The global lumen mask CAN create false transitions. Only edge_masks plus graph transitions are valid.",
           "TSV matching errors, if any, do not prove the underlying VTK geometry is invalid."]
    lines.extend(notes)
    for obj in overlapping[:25]:
        lines.append(f"  Forbidden mask overlap: edges {obj['edge_a']} vs {obj['edge_b']}, "
                     f"{obj['forbidden_overlap_pixels']} pixels outside true junction gates")
    (out_dir/"build_report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines[:7]));print(f"Outputs written to {out_dir.resolve()}")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("centerlines",type=Path,help="VMTK line model (.vtk or .vtp)")
    parser.add_argument("quantification_tsv",type=Path,help="Slicer centerline quantification TSV (RAS columns)")
    parser.add_argument("--out",type=Path,default=Path("vmr_output"))
    parser.add_argument("--resolution-mm",type=float,default=0.1)
    parser.add_argument("--graph-source",choices=["auto","tsv","prefix"],default="auto")
    parser.add_argument("--split-tol-mm",type=float,default=0.4,
                        help="3D correspondence tolerance for inferred shared prefixes")
    parser.add_argument("--inlet-tol-mm",type=float,default=0.5)
    parser.add_argument("--tsv-endpoint-tol-mm",type=float,default=0.5)
    parser.add_argument("--tsv-length-tol-mm",type=float,default=0.5)
    parser.add_argument("--projection-search",type=int,default=96,
                        help="random normal directions beyond PCA; 0 means PCA only")
    args=parser.parse_args(argv)
    if args.resolution_mm <= 0 or args.split_tol_mm <= 0 or args.projection_search < 0:
        parser.error("Resolution/tolerance must be positive, projection-search >=0")
    paths,space=read_polydata(args.centerlines)
    rows=read_tsv(args.quantification_tsv)
    notes=[]
    graph=None
    if args.graph_source in ("tsv","auto"):
        branches,errors=try_tsv_branches(paths,rows,space,args.tsv_endpoint_tol_mm,args.tsv_length_tol_mm)
        if errors:
            notes.append(f"TSV matching: {len(rows)-len(errors)}/{len(rows)} rows matched; "
                         f"first mismatch: {errors[0]}")
            if args.graph_source=="tsv":
                raise ValueError("Requested strict TSV graph but row matching failed.\n"+"\n".join(errors[:10]))
        else:
            try:
                graph=build_tsv_graph(branches)
                notes.append(f"TSV matching: {len(rows)}/{len(rows)} branch intervals validated")
            except ValueError as err:
                notes.append(f"TSV produced invalid graph: {err}")
                if args.graph_source=="tsv": raise
    if graph is None:
        oriented, inlet_spread=orient_full_paths(paths,args.inlet_tol_mm)
        graph=infer_prefix_tree(oriented,split_tol_mm=args.split_tol_mm)
        method="vtk_prefix_inferred"
        notes.append("WARNING: INFERRED topology, not confirmed branch segmentation. Visually validate against VTK/TSV.")
        notes.append(f"3D inlet spread around mean: {inlet_spread:.4f} mm; prefix split tolerance: {args.split_tol_mm} mm")
    else:
        method="tsv_matched"
    nodes,edges,root=graph
    if len(edges)>1000:
        raise ValueError("More than 1000 topology edges; check input data and tolerances")
    origin,x,y,normal,score,overlaps=choose_projection(nodes,edges,args.projection_search)
    mask,edge_masks,clearance,raster_origin,components=rasterize(edges,origin,x,y,args.resolution_mm)
    export(args.out,args.centerlines,args.quantification_tsv,space,method,notes,nodes,edges,root,
           origin,x,y,normal,score,overlaps,mask,edge_masks,clearance,raster_origin,args.resolution_mm,components)

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}",file=sys.stderr)
        sys.exit(2)
