#!/usr/bin/env bash
#
# One-time EC2 host provisioning for prod-rag.
#
# Run this ONCE, manually, over SSH on a fresh instance — not part of the
# CI/CD pipeline. It formats and mounts the data EBS volume, creates the
# persistent chroma/logs directories the container bind-mounts into, and
# installs Docker if missing.
#
# BEFORE RUNNING:
#   1. Attach a second EBS volume to the instance (the root volume holds
#      the OS; this is a separate volume for app data so it survives an
#      instance replacement).
#   2. Run `lsblk` and confirm DATA_DEVICE below actually points at the
#      *blank* data volume, not the root volume. Nitro instance types
#      (t3, t3a, ...) expose EBS volumes as /dev/nvme*n1, not /dev/xvdf —
#      the traditional name AWS's console shows is only a hint.
#   3. This script formats DATA_DEVICE if (and only if) it has no
#      filesystem yet. If you're re-running this on an already-formatted
#      volume, the format step is skipped automatically — it will not
#      touch existing data.

set -euo pipefail

DATA_DEVICE="/dev/nvme1n1"      # verify with `lsblk` before running
MOUNT_POINT="/mnt/prod-rag-data"
APP_UID=1000                     # must match the Dockerfile's `app` user
APP_GID=1000

echo "== Checking for Docker =="
if ! command -v docker >/dev/null 2>&1; then
    echo "Installing Docker..."
    sudo apt-get update
    sudo apt-get install -y ca-certificates curl
    sudo install -m 0755 -d /etc/apt/keyrings
    sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
    sudo chmod a+r /etc/apt/keyrings/docker.asc
    echo \
        "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu \
        $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
        sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
    sudo apt-get update
    sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
    sudo usermod -aG docker "$USER"
    echo "Docker installed. Log out/in for the docker group membership to take effect."
else
    echo "Docker already installed, skipping."
fi

echo "== Checking data volume filesystem =="
if [ ! -b "$DATA_DEVICE" ]; then
    echo "ERROR: $DATA_DEVICE not found. Run 'lsblk' and fix DATA_DEVICE in this script." >&2
    exit 1
fi

if sudo blkid "$DATA_DEVICE" >/dev/null 2>&1; then
    echo "$DATA_DEVICE already has a filesystem — leaving it untouched."
else
    echo "$DATA_DEVICE is blank. Formatting as ext4 (one-time, destructive to THIS device only)..."
    sudo mkfs.ext4 "$DATA_DEVICE"
fi

echo "== Mounting =="
sudo mkdir -p "$MOUNT_POINT"
if ! mountpoint -q "$MOUNT_POINT"; then
    sudo mount "$DATA_DEVICE" "$MOUNT_POINT"
fi

DEVICE_UUID=$(sudo blkid -s UUID -o value "$DATA_DEVICE")
FSTAB_LINE="UUID=$DEVICE_UUID $MOUNT_POINT ext4 defaults,nofail 0 2"
if ! grep -qs "$DEVICE_UUID" /etc/fstab; then
    echo "Adding fstab entry so this survives a reboot..."
    echo "$FSTAB_LINE" | sudo tee -a /etc/fstab > /dev/null
else
    echo "fstab entry already present, skipping."
fi

echo "== Creating persistent app directories =="
sudo mkdir -p "$MOUNT_POINT/chroma" "$MOUNT_POINT/logs"
sudo chown -R "$APP_UID:$APP_GID" "$MOUNT_POINT/chroma" "$MOUNT_POINT/logs"

echo "== Done =="
echo "Persistent chroma dir: $MOUNT_POINT/chroma"
echo "Persistent logs dir:   $MOUNT_POINT/logs"
echo "Use these in every 'docker run' (see deploy/run.sh):"
echo "  -v $MOUNT_POINT/chroma:/app/chroma -v $MOUNT_POINT/logs:/app/logs"
