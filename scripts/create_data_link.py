#!/usr/bin/env python
from pathlib import Path
import re

def main(indir: str, outdir: str):
    pattern = "spacepoints_evt*.dat"
    all_files = list(Path(indir).rglob("spacepoints_evt*.dat"))
    tot_files = len(all_files)
    print(f"total {tot_files}")
    print(all_files[0])
    max_folders = 40

    id_pattern = "spacepoints_evt([0-9]*).dat"
    regrex = re.compile(id_pattern)

    def find_evt_id(fname):
        matched = regrex.search(fname.name)
        if matched is None:
            return None
        evtid = int(matched.group(1).strip())
        return evtid

    tot_evtid = 1
    filename_terms = ["clusters", "particles", "spacepoints"]
    for idx in range(max_folders):
        sub_dir = Path(indir) / f"J{idx+1:03d}"
        filenames = list(sub_dir.glob(pattern))
        filenames.sort()
        evtids = [find_evt_id(x) for x in filenames]
        for evtid in evtids:
            for terms in filename_terms:
                dst_fname = sub_dir / f"{terms}_evt{evtid}.dat"
                src_fname = Path(outdir) / f"{terms}_evt{tot_evtid}.dat"
                # print(src_fname, dst_fname)
                src_fname.symlink_to(dst_fname)
            tot_evtid += 1


if __name__ == "__main__":
    indir = "/global/home/users/xju/projects/ITk/BugFixed2023DataFullEvents/athena_events/v1_processed"
    outdir = "/global/home/users/xju/projects/ITk/BugFixed2023DataFullEvents/athena_events/data"
    main(indir, outdir)
