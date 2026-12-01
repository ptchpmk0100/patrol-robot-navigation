#!/usr/bin/env python3
"""Send set_pose requests for the scenario driver from a process that has no subscriptions.

In one Python process, callbacks arriving at a few hundred hertz starve the request and its reply, so most
requests time out. Reads one JSON object per line on stdin (name, x, y, z, yaw); at end of input prints
``{"requests": n, "failed_requests": m}``.
"""
import json
import math
import signal
import sys

from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.pose_pb2 import Pose
from gz.transport13 import Node


def main():
    signal.signal(signal.SIGINT, signal.SIG_IGN)          # the driver closes stdin; the totals must still be printed
    node, service = Node(), sys.argv[1]
    requests = failed = 0
    for line in sys.stdin:
        item = json.loads(line)
        request = Pose()
        request.name = item["name"]
        request.position.x, request.position.y, request.position.z = item["x"], item["y"], item["z"]
        request.orientation.z, request.orientation.w = math.sin(item["yaw"] / 2), math.cos(item["yaw"] / 2)
        ok, reply = node.request(service, request, Pose, Boolean, 500)
        requests += 1
        failed += not (ok and reply.data)
    print(json.dumps({"requests": requests, "failed_requests": failed}), flush=True)


if __name__ == "__main__":
    main()
