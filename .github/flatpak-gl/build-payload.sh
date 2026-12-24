#!/bin/bash
# build-payload.sh COMMIT OUTPUT.tar
#
# Builds the Flatpak GL extension for every supported Freedesktop runtime from
# one Mesa commit and packs the OSTree repository as OUTPUT.tar (top directory
# "repo"). Runs as root in a privileged fedora:44 aarch64 container; the build
# itself runs as an ordinary user, because bubblewrap needs one.
set -euo pipefail
commit=${1:?Mesa commit}
output=$(realpath -m "${2:?output tar}")
[[ $commit =~ ^[0-9a-f]{40}$ ]]
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
branches=(25.08 26.08)

if [[ $(id -u) == 0 ]]; then
  dnf install -y -q flatpak flatpak-builder ostree dbus-daemon python3 git tar gzip curl
  useradd -m glbuilder
  # flatpak-builder names a cache ref after this path: letters and dashes only.
  install -d -o glbuilder "$(dirname "$output")" /var/tmp/gl-work
  exec runuser -u glbuilder -- env HOME=/home/glbuilder \
    dbus-run-session -- bash "$here/build-payload.sh" "$commit" "$output"
fi

retry() {
  local attempt
  for attempt in 1 2 3; do
    "$@" && return 0
    sleep $((attempt * 10))
  done
  return 1
}

work=/var/tmp/gl-work
export AURORA_MESA_COMMIT=$commit AURORA_MESA_ARCHIVE=$work/mesa-$commit.tar.gz
retry curl -fsSL -o "$AURORA_MESA_ARCHIVE" \
  "https://codeload.github.com/aurora-silicon/mesa/tar.gz/$commit"
retry flatpak remote-add --user --if-not-exists flathub \
  https://dl.flathub.org/repo/flathub.flatpakrepo
for branch in "${branches[@]}"; do
  retry flatpak install --user --noninteractive --no-related -y flathub \
    "org.freedesktop.Platform/aarch64/$branch" \
    "org.freedesktop.Sdk/aarch64/$branch" \
    "org.freedesktop.Sdk.Extension.llvm22/aarch64/$branch"
  bash "$here/build-extension.sh" "$branch" "$work/repo" "$work/work-$branch"
  rm -rf "$work/work-$branch"
done
python3 "$here/validate-repository.py" --repo "$work/repo" --commit "$commit"
# ostree checkout leaves an uncompressed cache that is not part of the payload.
rm -rf "$work/repo/uncompressed-objects-cache"
tar --sort=name --owner=0 --group=0 --numeric-owner -cf "$output" -C "$work" repo
sha256sum "$output"
