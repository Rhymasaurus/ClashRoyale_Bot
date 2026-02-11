#!/usr/bin/env bash
# Build a custom WSL2 kernel with binder + ashmem support for Redroid.
# Run this INSIDE WSL2 (not PowerShell).
#
# Usage: bash build_wsl_kernel.sh
# After completion, restart WSL: wsl --shutdown (from PowerShell)
set -euo pipefail

# --- Config ---
# Match your current WSL kernel version or use latest
KERNEL_TAG="linux-msft-wsl-6.6.36.6"
KERNEL_URL="https://github.com/microsoft/WSL2-Linux-Kernel/archive/refs/tags/${KERNEL_TAG}.tar.gz"
KERNEL_DIR="$HOME/WSL2-Linux-Kernel-${KERNEL_TAG}"
WIN_USER=$(cmd.exe /C "echo %USERNAME%" 2>/dev/null | tr -d '\r')
BZIMAGE_DEST="/mnt/c/Users/${WIN_USER}/bzImage"

echo "=== WSL2 Custom Kernel Builder (Redroid) ==="
echo "Kernel: ${KERNEL_TAG}"
echo "Windows user: ${WIN_USER}"
echo "bzImage destination: ${BZIMAGE_DEST}"
echo ""

# --- 1. Install build dependencies ---
echo "[1/6] Installing build dependencies..."
sudo apt update -qq
sudo apt install -y \
    git bc build-essential flex bison libssl-dev libelf-dev \
    dwarves libncurses-dev wget

# --- 2. Download kernel source ---
echo "[2/6] Downloading kernel source..."
cd "$HOME"
if [ ! -d "${KERNEL_DIR}" ]; then
    wget -q --show-progress -O kernel.tar.gz "${KERNEL_URL}"
    tar -xf kernel.tar.gz
    rm kernel.tar.gz
else
    echo "  Already downloaded."
fi

# --- 3. Configure kernel ---
echo "[3/6] Configuring kernel..."
cd "${KERNEL_DIR}"
cp Microsoft/config-wsl .config

# Enable Android binder + ashmem
./scripts/config --file .config \
    --enable CONFIG_ANDROID \
    --enable CONFIG_ANDROID_BINDER_IPC \
    --set-str CONFIG_ANDROID_BINDER_DEVICES "binder,hwbinder,vndbinder" \
    --enable CONFIG_ANDROID_BINDERFS \
    --enable CONFIG_STAGING \
    --enable CONFIG_ASHMEM \
    --enable CONFIG_IPV6_ROUTER_PREF \
    --enable CONFIG_IPV6_ROUTE_INFO \
    --enable CONFIG_IPV6_MULTIPLE_TABLES \
    --enable CONFIG_IPV6_SUBTREES \
    --enable CONFIG_DMABUF_HEAPS \
    --enable CONFIG_DMABUF_HEAPS_SYSTEM

make olddefconfig

# --- 4. Compile ---
JOBS=$(($(nproc) - 1))
[ "${JOBS}" -lt 1 ] && JOBS=1
echo "[4/6] Compiling kernel with ${JOBS} jobs (this takes 10-30 min)..."
make -j "${JOBS}"
sudo make modules_install

# --- 5. Deploy bzImage ---
echo "[5/6] Copying bzImage to Windows..."
cp arch/x86/boot/bzImage "${BZIMAGE_DEST}"

# --- 6. Create .wslconfig ---
echo "[6/6] Writing .wslconfig..."
WSLCONFIG="/mnt/c/Users/${WIN_USER}/.wslconfig"
# Preserve existing config but update/add kernel line
if [ -f "${WSLCONFIG}" ]; then
    # Remove old kernel line if present
    grep -v "^kernel=" "${WSLCONFIG}" | grep -v "^\[wsl2\]" > /tmp/wslconfig.tmp || true
    echo "[wsl2]" > "${WSLCONFIG}"
    echo "kernel=C:\\\\Users\\\\${WIN_USER}\\\\bzImage" >> "${WSLCONFIG}"
    cat /tmp/wslconfig.tmp >> "${WSLCONFIG}" 2>/dev/null || true
    rm -f /tmp/wslconfig.tmp
else
    cat > "${WSLCONFIG}" << EOF
[wsl2]
kernel=C:\\Users\\${WIN_USER}\\bzImage
EOF
fi

echo ""
echo "=== Build Complete ==="
echo ""
echo "Next steps:"
echo "  1. Open PowerShell and run:  wsl --shutdown"
echo "  2. Reopen WSL"
echo "  3. Verify:  uname -r  (should show ${KERNEL_TAG#linux-msft-wsl-})"
echo "  4. Load modules:"
echo "       sudo modprobe binder_linux devices=\"binder,hwbinder,vndbinder\""
echo "       sudo modprobe ashmem_linux"
echo "  5. Verify:  ls -la /dev/binder /dev/hwbinder /dev/vndbinder"
echo "  6. Run Redroid:  docker compose up redroid"
