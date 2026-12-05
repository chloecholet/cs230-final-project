#!/usr/bin/env python3
"""Smoke-test every root-to-outlet centerline using geometry.VMRGeometry.

This verifies *algorithmic* reachability and gate consistency for a point robot
(or an explicitly chosen robot radius). It is not anatomical validation and
cannot replace inspecting the source 3D centerlines and the graph in Slicer.

Usage (from src/): python simulator/validate_map.py ../data/processed/0028
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
from geometry import VMRGeometry


def route_edges(geometry,leaf):
    root=geometry.graph["root_node"]
    result=[]
    node=leaf
    while node != root:
        parent=[e for e in geometry.edges if e["target_node"]==node]
        if len(parent)!=1:
            raise ValueError(f"Node {node} does not have one unique parent edge")
        edge=parent[0]
        result.append(edge["id"])
        node=edge["source_node"]
    return result[::-1]


def follow_centerline(geo,route,robot_radius_mm,step_mm):
    initial_edge=geo.edges[route[0]]
    pos=np.asarray(initial_edge["points_2d_mm"][0],dtype=float)
    try:
        state=geo.locate(route[0],pos,robot_radius_mm)
    except ValueError as exc:
        return False,0,f"start is not feasible: {exc}"
    steps=0
    for edge_id in route:
        edge=geo.edges[edge_id]
        pts3=np.asarray(edge["points_3d_mm"])
        pts2=np.asarray(edge["points_2d_mm"])
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts3,axis=0),axis=1))]
        n=max(2,int(np.ceil(arc[-1]/step_mm))+1)
        sampled_s=np.linspace(0,arc[-1],n)
        xy=np.column_stack([np.interp(sampled_s,arc,pts2[:,j]) for j in range(2)])
        for dest in xy[1:]:
            result=geo.trace_segment(pos,dest,state.edge_id,state.s_3d_mm,robot_radius_mm)
            steps+=1
            if not result.allowed:
                return False,steps,f"blocked on edge {edge_id} (active {state.edge_id}): {result.reason}"
            pos,state=dest,result
    if state.edge_id != route[-1]:
        return False,steps,f"wrong final edge {state.edge_id}; expected {route[-1]}"
    return True,steps,"ok"


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--robot-radius-mm",type=float,default=0.)
    ap.add_argument("--step-mm",type=float,default=.10)
    args=ap.parse_args()
    geo=VMRGeometry(args.folder)
    reports=[]
    for target in geo.graph["outlet_nodes"]:
        route=route_edges(geo,target)
        success,n,msg=follow_centerline(geo,route,args.robot_radius_mm,args.step_mm)
        reports.append(dict(outlet_node=target,route_edge_ids="-".join(map(str,route)),
                            successful=success,steps=n,notes=msg))
        print(f"Outlet {target:3d} | {'PASS' if success else 'FAIL'} | {n:4d} moves | {msg}")
    output=args.folder/"validation_routes.csv"
    with output.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(reports[0]));w.writeheader();w.writerows(reports)
    passed=sum(r["successful"] for r in reports)
    print(f"Passed {passed}/{len(reports)} routes (robot radius {args.robot_radius_mm:.2f} mm). Saved {output}")
    if passed != len(reports):raise SystemExit(1)

if __name__=="__main__": main()
