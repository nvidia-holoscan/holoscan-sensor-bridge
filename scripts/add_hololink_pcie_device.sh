#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# add_hololink_pcie_device.sh -- bind PCIe devices the hololink_pcie_drv ID table does not
# list to the driver, without editing or rebuilding it.
#
#   add_hololink_pcie_device.sh [--no-persist] [--dry-run] VENDOR:DEVICE [VENDOR:DEVICE ...]
#
#   VENDOR:DEVICE  a PCI vendor and device ID in hex, as `lspci -nn` prints them
#                  (e.g. 1172:a3c1; a 0x prefix is accepted)
#   --no-persist   only bind for this boot. By default a udev rule is also installed
#                  (/etc/udev/rules.d/98-hololink-pcie-ids.rules) that, whenever a matching
#                  device appears, marks it for this driver (its driver_override) and loads
#                  and binds it, so the binding survives reboots and device re-enumeration.
#                  The driver_override stays on the device across a module reload, so the
#                  driver takes the device again when it is reloaded.
#   --dry-run      print the privileged commands instead of running them
#
# For each ID the script:
#   1. checks that the hololink_pcie_drv kernel module exists (installed or loaded), and
#      loads it when it is installed but not loaded;
#   2. writes the ID to /sys/bus/pci/drivers/hololink_pcie/new_id, which makes the PCI core
#      bind every matching device now, and sets each present matching device's
#      driver_override to the driver, so a later module reload (which discards the dynamic
#      IDs) binds it again;
#   3. unless --no-persist, installs the udev rule above.
#
# If a matching device is present but still unbound afterwards, the module has to be reloaded.
# The script says so and asks before doing it, and only offers it when no process has
# /dev/hololink_pcie* open. Answering n prints the commands to run later; rebooting also works.
# Neither mode needs to be run as root; sudo is used where required.
set -euo pipefail

MOD=hololink_pcie_drv
PCI_DRIVER=hololink_pcie          # the pci_driver name: /sys/bus/pci/drivers/<this>
DRV_SYSFS=/sys/bus/pci/drivers/$PCI_DRIVER
RULE=/etc/udev/rules.d/98-hololink-pcie-ids.rules
PERSIST=1
DRY_RUN=0
IDS=()

usage() { awk 'NR >= 4 && /^set -e/ { exit } NR >= 4 { print }' "$0" | sed 's/^# \{0,1\}//'; }
die() { echo "FAIL: $*" >&2; exit 1; }
step() { printf '\n== %s\n' "$*"; }

while [ $# -gt 0 ]; do
    case "$1" in
        --no-persist) PERSIST=0 ;;
        --dry-run | -n) DRY_RUN=1 ;;
        -h | --help) usage; exit 0 ;;
        -*) die "unknown option: $1 (see --help)" ;;
        *)
            id=${1,,}
            id=${id//0x/}
            [[ $id =~ ^[0-9a-f]{1,4}:[0-9a-f]{1,4}$ ]] ||
                die "'$1' is not a VENDOR:DEVICE hex pair (e.g. 1172:a3c1)"
            printf -v id '%04x:%04x' "0x${id%%:*}" "0x${id##*:}"
            IDS+=("$id")
            ;;
    esac
    shift
done
[ ${#IDS[@]} -gt 0 ] || { usage >&2; die "give at least one VENDOR:DEVICE"; }

SUDO=""
if [ "$(id -u)" != 0 ]; then
    command -v sudo >/dev/null 2>&1 || die "not root and sudo is not available"
    SUDO=sudo
fi
run() {
    if [ "$DRY_RUN" = 1 ]; then
        echo "  [dry-run] ${SUDO:+$SUDO }$*"
    elif [ -n "$SUDO" ]; then
        "$SUDO" "$@"
    else
        "$@"
    fi
}
# Write $2 to the (root-owned) file $1.
write_file() {
    if [ "$DRY_RUN" = 1 ]; then
        echo "  [dry-run] write to $1:"
        printf '%s\n' "$2" | sed 's/^/      /'
    else
        printf '%s\n' "$2" | ${SUDO:+$SUDO }tee "$1" >/dev/null
    fi
}

# ---------------------------------------------------------------------------------------
# 1. The driver must exist.
# ---------------------------------------------------------------------------------------
step "Checking for $MOD"
if [ ! -d "/sys/module/$MOD" ]; then
    if ! modinfo "$MOD" >/dev/null 2>&1; then
        cat >&2 <<EOF
FAIL: the $MOD kernel module is neither loaded nor installed for $(uname -r).
Build the hololink_pcie_drv kernel-mode driver and deploy it with:

    cmake --build <cmake build directory> --target hololink_pcie_drv
    scripts/deploy_pcie_kmod.sh --path <cmake build directory>/ehsb/kmod

(the driver is normally in <cmake build directory>/ehsb/kmod), then run this script again.
EOF
        exit 1
    fi
    echo "  installed but not loaded: modprobe $MOD"
    run modprobe "$MOD"
fi
[ "$DRY_RUN" = 1 ] || [ -d "$DRV_SYSFS" ] ||
    die "$MOD is loaded but $DRV_SYSFS is missing (is the pci_driver registered? see dmesg)"

# ---------------------------------------------------------------------------------------
# 2. Add each ID.
# ---------------------------------------------------------------------------------------
add_ids() {
    local id vendor device out
    for id in "${IDS[@]}"; do
        vendor=${id%%:*}
        device=${id##*:}
        if [ "$DRY_RUN" = 1 ]; then
            echo "  [dry-run] echo $vendor $device > $DRV_SYSFS/new_id"
        elif out=$(echo "$vendor $device" | ${SUDO:+$SUDO }tee "$DRV_SYSFS/new_id" 2>&1 >/dev/null); then
            echo "  $id: added"
        elif [[ $out == *"File exists"* ]]; then
            echo "  $id: already in the driver's ID table"
        else
            die "writing $id to $DRV_SYSFS/new_id failed: $out"
        fi
    done
}

# The BDFs of the devices matching $IDS that are present.
present_devices() {
    local dev id
    for dev in /sys/bus/pci/devices/*; do
        id="$(<"$dev/vendor")"
        id="${id#0x}:$(<"$dev/device")"
        id=${id//0x/}
        for want in "${IDS[@]}"; do
            [ "$id" = "$want" ] && basename "$dev"
        done
    done
}

# Set driver_override on every present matching device (applied now; udev does the same
# when a device appears). A reload of the module then rebinds them without the dynamic IDs.
override_devices() {
    local bdf
    for bdf in $(present_devices); do
        if [ "$DRY_RUN" = 1 ]; then
            echo "  [dry-run] echo $PCI_DRIVER > /sys/bus/pci/devices/$bdf/driver_override"
        elif ! echo "$PCI_DRIVER" | ${SUDO:+$SUDO }tee "/sys/bus/pci/devices/$bdf/driver_override" >/dev/null 2>&1; then
            echo "  $bdf: could not set driver_override (kernel without it?); the IDs alone bind it now" >&2
        fi
    done
}

# Prints "unbound" lines for present matching devices the driver does not own.
report_devices() {
    local bdf drv n=0 unbound=0
    for bdf in $(present_devices); do
        n=$((n + 1))
        drv=$(basename "$(readlink -f "/sys/bus/pci/devices/$bdf/driver" 2>/dev/null)" 2>/dev/null || true)
        if [ "$drv" = "$PCI_DRIVER" ]; then
            echo "  $bdf: bound to $PCI_DRIVER"
        else
            echo "  $bdf: NOT bound (driver: ${drv:-none})"
            unbound=$((unbound + 1))
        fi
    done
    [ $n -gt 0 ] || echo "  no matching device is present right now (it will bind when it appears)"
    UNBOUND=$unbound
}

step "Adding IDs to $PCI_DRIVER"
add_ids
override_devices

# ---------------------------------------------------------------------------------------
# 3. Persist through udev.
# ---------------------------------------------------------------------------------------
if [ "$PERSIST" = 1 ]; then
    step "Installing the udev rule $RULE"
    # The rule runs as root, so the path is fixed to a system location rather than taken
    # from the invoking user's PATH.
    MODPROBE=""
    for p in /usr/sbin/modprobe /sbin/modprobe /usr/bin/modprobe /bin/modprobe; do
        [ -x "$p" ] && { MODPROBE=$p; break; }
    done
    [ -n "$MODPROBE" ] || die "no modprobe under /usr/sbin, /sbin, /usr/bin or /bin"
    # IDs already persisted by earlier runs stay; rules are regenerated from the union.
    ALL=("${IDS[@]}")
    if [ -r "$RULE" ]; then
        while read -r old; do ALL+=("$old"); done < <(sed -n 's/^# id: //p' "$RULE")
    fi
    mapfile -t ALL < <(printf '%s\n' "${ALL[@]}" | sort -u)
    RULE_TEXT=$(
        echo "# Generated by add_hololink_pcie_device.sh: binds these PCIe devices to $MOD."
        echo "# Edit by re-running the script; the '# id:' lines are its record of what is listed."
        for id in "${ALL[@]}"; do
            v=${id%%:*}
            d=${id##*:}
            echo "# id: $id"
            echo "ACTION==\"add\", SUBSYSTEM==\"pci\", ATTR{vendor}==\"0x$v\", ATTR{device}==\"0x$d\", ATTR{driver_override}=\"$PCI_DRIVER\", RUN+=\"/bin/sh -c '$MODPROBE $MOD; echo %k > /sys/bus/pci/drivers_probe'\""
        done
    )
    write_file "$RULE" "$RULE_TEXT"
    if command -v udevadm >/dev/null 2>&1; then
        run udevadm control --reload
    else
        echo "  udevadm not found: the rule takes effect after the next reboot"
    fi
    echo "  the binding will be redone for these IDs on every boot and whenever the device appears"
else
    echo
    echo "--no-persist: the binding lasts until the module is unloaded or the machine reboots."
fi

# ---------------------------------------------------------------------------------------
# Result, and a module reload only if a present device is still unbound.
# ---------------------------------------------------------------------------------------
step "Result"
UNBOUND=0
[ "$DRY_RUN" = 1 ] || report_devices
[ "$UNBOUND" -gt 0 ] || { echo; echo "Done."; exit 0; }

RELOAD_CMD="sudo rmmod $MOD && sudo modprobe $MOD"
for id in "${IDS[@]}"; do
    RELOAD_CMD="$RELOAD_CMD && echo \"${id%%:*} ${id##*:}\" | sudo tee $DRV_SYSFS/new_id >/dev/null"
done
echo
echo "A matching device is present but did not bind. Reloading $MOD usually fixes this;"
echo "the IDs are added again after the reload (the devices' driver_override rebinds them too)."

holders=""
if command -v fuser >/dev/null 2>&1; then
    # Only existing nodes: with none (the unbound-board case) an unexpanded glob would make
    # fuser print an error that looks like a holder.
    nodes=()
    for node in /dev/hololink_pcie*; do
        [ -e "$node" ] && nodes+=("$node")
    done
    if [ ${#nodes[@]} -gt 0 ]; then
        holders=$(${SUDO:+$SUDO }fuser -v "${nodes[@]}" 2>&1 | grep -v '^ *$' || true)
    fi
fi
if [ -n "$holders" ]; then
    echo "NOT reloading: /dev/hololink_pcie* is in use:" >&2
    echo "$holders" >&2
    echo "Stop those processes, then run: $RELOAD_CMD" >&2
    echo "(or reboot at your next opportunity)" >&2
    exit 2
fi

proceed=n
if [ -t 0 ]; then
    echo "WARNING: this unloads $MOD; the endpoints go away briefly and any application"
    echo "that has not yet opened them will not find them until the reload finishes."
    read -r -p "Reload $MOD now? [y/N] " proceed || proceed=n
fi
case "$proceed" in
    y | Y | yes | YES)
        run rmmod "$MOD"
        run modprobe "$MOD"
        step "Re-adding IDs after the reload"
        add_ids
        step "Result"
        report_devices
        [ "$UNBOUND" -eq 0 ] || die "still unbound after the reload; check 'dmesg | grep hololink_pcie'"
        echo; echo "Done."
        ;;
    *)
        echo "Not reloading. At your next opportunity either run:"
        echo "    $RELOAD_CMD"
        echo "or reboot."
        exit 2
        ;;
esac
