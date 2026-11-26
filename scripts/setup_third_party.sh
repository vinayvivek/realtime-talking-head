#!/usr/bin/env bash
# Clone third-party code at the exact commits used for every reported number, and fetch SyncNet eval weights.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party
[ -d third_party/MuseTalk ] || git clone https://github.com/TMElyralab/MuseTalk.git third_party/MuseTalk
git -C third_party/MuseTalk checkout -q 2536eaf06b85f775d8e04b7fd81bf6699155a58d
[ -d third_party/syncnet_python ] || git clone https://github.com/joonson/syncnet_python.git third_party/syncnet_python
git -C third_party/syncnet_python checkout -q 907c0b579c2e2d83f0eae1b2ac9e720cde4e5623
cd third_party/syncnet_python
mkdir -p data detectors/s3fd/weights
[ -f data/syncnet_v2.model ] || curl -sSfL --retry 3 http://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model -o data/syncnet_v2.model
[ -f detectors/s3fd/weights/sfd_face.pth ] || curl -sSfL --retry 3 https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/sfd_face.pth -o detectors/s3fd/weights/sfd_face.pth
echo "third-party ready: MuseTalk@2536eaf syncnet_python@907c0b5"
