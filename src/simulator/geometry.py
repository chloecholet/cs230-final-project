#!/usr/bin/env python3
"""Topology-aware artery geometry loader and continuous motion checker.

Used by VMRVesselEnv. The physical state is (position_xy_mm, edge_id, s_3d_mm),
not only (x, y).

Units: variables are suffixed `_mm` for historical reasons, but the VMR models
are in centimetres, so every `_mm` length is actually in cm.

The 2D global lumen mask is NOT safe for collision checking: projected tubes
can overlap even when the 3D segments are not connected. This reader uses
per-edge masks, the graph's shared nodes, and an arclength-continuity check.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import heapq
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree


@dataclass
class MotionResult:
    allowed: bool
    edge_id: int
    s_3d_mm: float
    reason: str = ""


class VMRGeometry:
    def __init__(self, folder):
        folder=Path(folder)
        with (folder/"artery_graph.json").open(encoding="utf-8") as f:
            self.graph=json.load(f)
        if self.graph.get("schema_version")!=1:
            raise ValueError("Unsupported artery_graph.json schema")
        with np.load(folder/"artery_map.npz") as arrays:
            self.lumen_mask=arrays["lumen_mask"].astype(bool)
            self.edge_masks=arrays["edge_masks"].astype(bool)
            self.pixel_mm=float(arrays["pixel_size_mm"])
            self.xy_origin=np.asarray(arrays["origin_xmin_ymax_mm"],dtype=float)
        self.nodes=self.graph["nodes"]
        self.edges=self.graph["edges"]
        if self.edge_masks.shape!=(len(self.edges),*self.lumen_mask.shape):
            raise ValueError("Edge mask dimensions do not match graph")
        if [e["id"] for e in self.edges]!=list(range(len(self.edges))):
            raise ValueError("Graph edges must have contiguous integer IDs")
        self.H,self.W=self.lumen_mask.shape
        self.edge_clearance=np.asarray([
            np.maximum(distance_transform_edt(m)-.5,0)*self.pixel_mm
            for m in self.edge_masks],dtype=np.float32)
        self.node_xy=np.asarray([v["xy_2d_mm"] for v in self.nodes],dtype=float)
        self.gate_radius=np.asarray([v["gate_radius_mm"] for v in self.nodes],dtype=float)
        self.edge_data=[]
        for i,edge in enumerate(self.edges):
            pts3=np.asarray(edge["points_3d_mm"],dtype=float)
            pts2=np.asarray(edge["points_2d_mm"],dtype=float)
            rr=np.asarray(edge["radii_mm"],dtype=float)
            if len(pts3)!=len(pts2) or len(rr)!=len(pts2):
                raise ValueError(f"Edge {i} centerline arrays have different lengths")
            arc=np.concatenate([[0.],np.cumsum(np.linalg.norm(np.diff(pts3,axis=0),axis=1))])
            keep=np.concatenate([[True],np.diff(arc)>1e-9])
            arc,pts2,pts3,rr=arc[keep],pts2[keep],pts3[keep],rr[keep]
            if len(arc)<2:
                raise ValueError(f"Edge {i} has zero length")
            ss=np.linspace(0,arc[-1],max(2,int(np.ceil(arc[-1]/min(.08,self.pixel_mm)))+1))
            xy=np.column_stack([np.interp(ss,arc,pts2[:,k]) for k in range(2)])
            xyz=np.column_stack([np.interp(ss,arc,pts3[:,k]) for k in range(3)])
            radii=np.interp(ss,arc,rr)
            self.edge_data.append(dict(xy=xy,xyz=xyz,s=ss,r=radii,tree=cKDTree(xy),
                                       max_r=float(np.max(radii)),length=float(ss[-1])))
        # Some VMTK exports split sister edges at a reported junction even
        # when their 3D polylines share an initial ~1 mm physical trunk.
        # The segment is physically shared and branch identity is ambiguous
        # until the centerlines diverge. Transfers are permitted ONLY when
        # their interpolated 3D points remain closely coincident (0.10 mm),
        # never because they intersect in the 2D projection.
        self.shared_prefix_3d_tol_mm = 0.10
        self.neighbors=[]
        for e in self.edges:
            allowed=[]
            for j,other in enumerate(self.edges):
                if e["id"]==j: continue
                shared={e["source_node"],e["target_node"]}&{other["source_node"],other["target_node"]}
                for node in shared:
                    allowed.append((j,int(node)))
            self.neighbors.append(allowed)

    def to_cell(self,xy):
        """Convert physical 2D (x,y) mm to (row,col) of nearest raster cell."""
        xy=np.asarray(xy,dtype=float)
        col=int(np.rint((xy[0]-self.xy_origin[0])/self.pixel_mm))
        row=int(np.rint((self.xy_origin[1]-xy[1])/self.pixel_mm))
        return row,col

    def pixel_to_xy(self,row,col):
        return np.array([self.xy_origin[0]+col*self.pixel_mm,
                         self.xy_origin[1]-row*self.pixel_mm],dtype=float)

    def free_on_edge(self,edge_id,xy,robot_radius_mm=0.):
        r,c=self.to_cell(xy)
        return (0<=r<self.H and 0<=c<self.W
                and bool(self.edge_masks[edge_id,r,c])
                and self.edge_clearance[edge_id,r,c]+1e-8>=robot_radius_mm)

    def edge_candidates(self,edge_id,xy,prev_s=None,robot_radius_mm=0.,window_mm=None):
        """Project a point to this edge without jumping to a distant 3D arc.

        A point must be within a tube around some sampled portion of the edge;
        the arclength window restricts correspondence at 2D self-overlaps.
        """
        if not self.free_on_edge(edge_id,xy,robot_radius_mm):
            return None
        data=self.edge_data[edge_id]
        # Search all nearby 2D samples, then filter by the 3D arclength state.
        sample_ids=data["tree"].query_ball_point(np.asarray(xy),r=data["max_r"]+self.pixel_mm)
        if not sample_ids:
            return None
        s=data["s"][sample_ids]
        distances=np.linalg.norm(data["xy"][sample_ids]-xy,axis=1)
        valid=distances <= data["r"][sample_ids]-robot_radius_mm + self.pixel_mm
        if prev_s is not None and window_mm is not None:
            valid &= np.abs(s-prev_s)<=window_mm
        if not valid.any():
            return None
        ids=np.where(valid)[0]
        # Slightly favour continuity in s; physical distance still dominates.
        costs=distances[ids]
        if prev_s is not None:
            costs=costs+0.015*np.abs(s[ids]-prev_s)
        k=int(ids[int(np.argmin(costs))])
        return float(s[k]),float(distances[k])

    def locate(self,edge_id,xy,robot_radius_mm=0.):
        """Initialize (edge_id,s_3d_mm) from a known edge and 2D location."""
        match=self.edge_candidates(edge_id,np.asarray(xy,dtype=float),robot_radius_mm=robot_radius_mm)
        if match is None:
            raise ValueError(f"Point {xy} is not inside edge {edge_id}")
        return MotionResult(True,edge_id,match[0],"initial_location")

    def _near_shared_node(self,edge_id,next_edge_id,node_id,xy,previous_s):
        near_gate=np.linalg.norm(xy-self.node_xy[node_id]) <= self.gate_radius[node_id]+0.5*self.pixel_mm
        old_edge=self.edges[edge_id]
        length=self.edge_data[edge_id]["length"]
        old_endpoint_s=0. if old_edge["source_node"]==node_id else length
        # Must actually be at the corresponding endpoint in 3D arc distance.
        max_endpoint_d=max(1.2,2*self.gate_radius[node_id])
        if near_gate and abs(previous_s-old_endpoint_s)<=max_endpoint_d:
            return True
        # Delayed identification when two sister edges physically overlap
        # for a short interval *after* their annotated source junction.
        a=self.edges[edge_id];b=self.edges[next_edge_id]
        if (self.graph.get("graph_method") == "tsv_matched" and
                a["source_node"] == b["source_node"] == node_id and
                0 <= previous_s < min(self.edge_data[edge_id]["length"],
                                      self.edge_data[next_edge_id]["length"])):
            xyz_a=np.column_stack([np.interp(previous_s,self.edge_data[edge_id]["s"],
                                                  self.edge_data[edge_id]["xyz"][:,k]) for k in range(3)])
            xyz_b=np.column_stack([np.interp(previous_s,self.edge_data[next_edge_id]["s"],
                                                  self.edge_data[next_edge_id]["xyz"][:,k]) for k in range(3)])
            return bool(np.linalg.norm(xyz_a-xyz_b) <= self.shared_prefix_3d_tol_mm)
        return False

    def trace_segment(self,start_xy,end_xy,edge_id,s_3d_mm,
                      robot_radius_mm=0.,sample_step_mm=None):
        """Check a continuous proposed movement and resolve the next edge.

        Switches require a shared real graph node, proximity to that node in
        projection AND proximity to the endpoint in tracked 3D arclength.
        No switch at a mere 2D projection intersection.

        Returns MotionResult; on collision, position/edge/s must remain unchanged.
        """
        if edge_id not in range(len(self.edges)):
            raise ValueError("Unknown edge ID")
        if robot_radius_mm<0:
            raise ValueError("robot_radius_mm must be nonnegative")
        start_xy=np.asarray(start_xy,dtype=float)
        end_xy=np.asarray(end_xy,dtype=float)
        if start_xy.shape!=(2,) or end_xy.shape!=(2,):
            raise ValueError("2D start/end coordinates required")
        if not self.free_on_edge(edge_id,start_xy,robot_radius_mm):
            return MotionResult(False,edge_id,s_3d_mm,"start_not_free_on_current_edge")
        jump=np.linalg.norm(end_xy-start_xy)
        if jump < 1e-12:
            return MotionResult(True,int(edge_id),float(s_3d_mm),"stationary")
        step=sample_step_mm or min(.04,.40*self.pixel_mm)
        n=max(1,int(np.ceil(jump/step)))
        # Current states: edge_id -> (s, switch_count, centerline_distance).
        states={int(edge_id):(float(s_3d_mm),0,0.)}
        for k in range(1,n+1):
            xy=start_xy+(end_xy-start_xy)*(k/n)
            next_states={}
            local_move=jump/n
            # Bound how far along 3D centerline s can move in one 2D sub-step.
            # This also prevents jumps along a self-overlapping projected branch.
            max_ds=max(.18,4*local_move)
            def push(e,s,count,d):
                best=next_states.get(e)
                score=d+0.07*count
                if best is None or score<best[2]+0.07*best[1]:
                    next_states[e]=(s,count,d)
            for old,(old_s,count,_) in states.items():
                stayed=self.edge_candidates(old,xy,old_s,robot_radius_mm,
                                            window_mm=max_ds)
                if stayed is not None:
                    push(old,stayed[0],count,stayed[1])
                for neighbor,node in self.neighbors[old]:
                    if not self._near_shared_node(old,neighbor,node,xy,old_s):
                        continue
                    next_edge=self.edges[neighbor]
                    endpoint_s=0. if next_edge["source_node"]==node else self.edge_data[neighbor]["length"]
                    moved=self.edge_candidates(neighbor,xy,endpoint_s,robot_radius_mm,
                                               window_mm=max(1.2,2*self.gate_radius[node]))
                    if moved is not None:
                        push(neighbor,moved[0],count+1,moved[1])
            states=next_states
            if not states:
                return MotionResult(False,edge_id,s_3d_mm,"wall_or_forbidden_topology")
        # Prefer the best geometrically supported edge, with a small switch cost.
        winner=min(states, key=lambda e:states[e][2]+0.07*states[e][1])
        return MotionResult(True,int(winner),float(states[winner][0]),"ok")

    @lru_cache(maxsize=4096)
    def _distances_from_node(self,target_node):
        """Dijkstra distances (in 3D mm) between graph nodes, ignoring flow direction."""
        target_node=int(target_node)
        if not 0<=target_node<len(self.nodes):
            raise ValueError("Unknown target node")
        neighbors=[[] for _ in self.nodes]
        for edge in self.edges:
            a=int(edge["source_node"]);b=int(edge["target_node"])
            length=float(edge["length_3d_mm"])
            neighbors[a].append((b,length));neighbors[b].append((a,length))
        distances=[float("inf")]*len(self.nodes)
        distances[target_node]=0.
        pq=[(0.,target_node)]
        while pq:
            d,v=heapq.heappop(pq)
            if d>distances[v]:continue
            for w,weight in neighbors[v]:
                if d+weight<distances[w]:
                    distances[w]=d+weight
                    heapq.heappush(pq,(d+weight,w))
        return np.asarray(distances)

    def graph_distance_mm(self,edge_id,s_3d_mm,target_node):
        """Approximate navigation distance via real 3D graph topology.

        Appropriate for early geodesic reward shaping. This is 3D centerline
        arclength, NOT the exact 2D shortest collision-free trajectory.
        """
        edge=self.edges[int(edge_id)]
        length=self.edge_data[int(edge_id)]["length"]
        s=float(np.clip(s_3d_mm,0,length))
        d=self._distances_from_node(int(target_node))
        return min(s+d[int(edge["source_node"])],
                   length-s+d[int(edge["target_node"])])

    def task_candidates(self,min_length_mm=2.):
        """Root-to-outlet tasks; verify robot-radius feasibility separately."""
        root=int(self.graph["root_node"])
        return [(root,int(leaf)) for leaf in self.graph["outlet_nodes"]
                if self._distances_from_node(int(leaf))[root]>=min_length_mm]


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser(description="Inspect a topology-aware VMR geometry")
    cli.add_argument("folder",type=Path)
    args=cli.parse_args()
    geo=VMRGeometry(args.folder)
    print(f"Map: {geo.W}x{geo.H}, {len(geo.edges)} edges, {len(geo.nodes)} nodes")
    print(f"Method: {geo.graph['graph_method']}")
    print(f"Forbidden projected overlaps: {len(geo.graph['forbidden_mask_overlap_pairs'])}")
    print(f"Root-to-outlet tasks: {len(geo.task_candidates())}")
