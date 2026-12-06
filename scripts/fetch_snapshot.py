import json
import os
import sys
from pathlib import Path

# Adjust sys.path to allow imports from the root
sys.path.insert(0, str(Path(__file__).parent.parent))

from jobfeed.sources.arbeitnow import ArbeitnowAdapter
from jobfeed.sources.remotive import RemotiveAdapter
from jobfeed.dedupe import deduplicate_jobs

def main():
    print("Starting snapshot fetch...")
    
    # 1. Fetch from Adapters
    arbeitnow = ArbeitnowAdapter()
    remotive = RemotiveAdapter()
    
    an_jobs = arbeitnow.fetch(max_items=200)
    rm_jobs = remotive.fetch(max_items=200)
    
    print(f"Fetched {len(an_jobs)} from Arbeitnow, {len(rm_jobs)} from Remotive.")
    
    # 2. Combine
    all_jobs = an_jobs + rm_jobs
    
    # 3. Deduplicate
    unique_jobs = deduplicate_jobs(all_jobs)
    print(f"After dedupe: {len(unique_jobs)} total.")
    
    # 4. Save to JSON
    out_dir = Path("data/live")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "snapshot_latest.json"
    
    # Convert dataclasses to dicts
    jobs_dict = [job.__dict__ for job in unique_jobs]
    
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(jobs_dict, f, indent=2)
        
    print(f"Saved snapshot to {out_file}")

if __name__ == "__main__":
    main()