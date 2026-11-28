#!/bin/sh
# Pack the prepared data into one archive to copy to the cluster. Leaves out the raw Hub shards (data/hf_shards),
# partial VAE copies (the cluster remakes them) and logs. Manifests use relative paths, so it unpacks anywhere.
#   sh scripts/package_data.sh            -> aigi_data_bundle.tar  (about 13 GB)
#   scp aigi_data_bundle.tar <cluster>:<project dir>/ ; tar -xf aigi_data_bundle.tar
set -e
cd "$(dirname "$0")/.."
python3 scripts/check_data.py data/train.csv data/val.csv data/manifests/*.csv
tar -cf aigi_data_bundle.tar data/raw data/manifests data/train.csv data/val.csv data/summary.json
ls -lh aigi_data_bundle.tar
