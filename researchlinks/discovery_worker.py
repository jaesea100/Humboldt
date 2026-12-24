"""Process one or more durable discovery jobs using the configured application."""
import argparse
import os
import socket
import uuid

from app_v2 import DiscoveryRequest, load_app
from discovery_jobs import run_once


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once",action="store_true",help="Exit when the queue is empty")
    parser.add_argument("--max-jobs",type=int,default=0,help="Exit after this many jobs; zero is unlimited")
    args=parser.parse_args()
    app=load_app();store=app.state.job_store
    if store is None:raise SystemExit("Set RESEARCHLINKS_JOB_DB before starting a worker")
    worker_id=f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    count=0
    while not args.max_jobs or count < args.max_jobs:
        worked=run_once(store,worker_id,lambda body:app.state.execute_discovery(DiscoveryRequest.model_validate(body)))
        if not worked:
            if args.once or args.max_jobs:break
            import time;time.sleep(1)
        else:count+=1
    print(f"worker={worker_id} processed={count}")


if __name__=="__main__":main()
