# [P3DCV-SCANNETPP] Mount ScanNet++ (DSLR + splits) from the cluster's read-only dataset store.
# Source this file on the compute node, OUTSIDE the container (mount-zip is a host tool), before
# in_container: the mounts live under the node's /tmp, which common.sh binds into the container.
#
#   source slurm/mount_scannetpp.sh
#   mount_scannetpp /tmp/$USER-scannetpp-$SLURM_JOB_ID      # -> $SCANNETPP_DATA, $SCANNETPP_SPLITS
#   ...
#   unmount_scannetpp /tmp/$USER-scannetpp-$SLURM_JOB_ID
#
# mount-zip (FUSE) reads the zip lazily from /mnt/datasets: nothing is copied, no quota is used.
# Measured (job 35377, kassel): the 372 GB DSLR zip mounts at once, decoding + resizing one
# 1752 x 1168 JPEG to 256 px takes ~37 ms in the container.

SCANNETPP_ROOT="${SCANNETPP_ROOT:-/mnt/datasets/scannetpp}"

mount_scannetpp() {
    local dir="$1"
    mkdir -p "$dir/dslr" "$dir/splits"
    mount-zip --skipextrafields -o allow_root "$SCANNETPP_ROOT/scannetpp_dslr.zip" "$dir/dslr"
    mount-zip --skipextrafields -o allow_root "$SCANNETPP_ROOT/splits.zip" "$dir/splits"
    export SCANNETPP_DATA="$dir/dslr" SCANNETPP_SPLITS="$dir/splits"
    echo "ScanNet++ mounted: $SCANNETPP_DATA ($(ls "$SCANNETPP_DATA/data" | wc -l) scenes), $SCANNETPP_SPLITS"
}

unmount_scannetpp() {
    local dir="$1"
    fusermount -u "$dir/dslr" 2>/dev/null || true
    fusermount -u "$dir/splits" 2>/dev/null || true
    rmdir "$dir/dslr" "$dir/splits" "$dir" 2>/dev/null || true
}
