#!/bin/bash
# build-extension.sh BRANCH REPO [WORKDIR]
#
# Builds org.freedesktop.Platform.GL.aurora//BRANCH for aarch64 from the Mesa
# archive AURORA_MESA_ARCHIVE of commit AURORA_MESA_COMMIT and exports it to
# the local OSTree repository REPO. Needs flatpak and flatpak-builder, and the
# aarch64 org.freedesktop.Platform//BRANCH, org.freedesktop.Sdk//BRANCH and
# org.freedesktop.Sdk.Extension.llvm22//BRANCH
# installed for the user. On an x86_64 host, qemu-user binfmt runs the build.
#
# The extension is exported with ExtensionOf priority 10, above GL.default.
# Flatpak lists GL drivers in priority order, and the first driver to provide a
# merged file name (the Vulkan ICD, 50_mesa.json, asahi_dri.so, ...)
# keeps it, so with both drivers enabled the Aurora files are the ones apps see.
set -euo pipefail
branch=${1:?runtime branch, e.g. 25.08}
repo=${2:?OSTree repository path}
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
work=${3:-$PWD/gl-aurora-$branch}
commit=${AURORA_MESA_COMMIT:?exact Mesa commit is required}
archive=${AURORA_MESA_ARCHIVE:?Mesa archive is required}
sha256=$(sha256sum "$archive" | cut -d' ' -f1)
libva_commit=${AURORA_LIBVA_COMMIT:-961df5dfeb9ebd7756106eb42edd12ebd584a5a2}
libva_sha256=${AURORA_LIBVA_SHA256:-dc3ac255e02cb3d618708550f787571559d558e212c4fa3855bae9f088c3195d}
[[ $branch == 25.08 || $branch == 26.08 ]]
[[ $commit =~ ^[0-9a-f]{40}$ && $sha256 =~ ^[0-9a-f]{64}$ && $archive == /* ]]
[[ $libva_commit =~ ^[0-9a-f]{40}$ && $libva_sha256 =~ ^[0-9a-f]{64}$ ]]
mkdir -p "$work"
manifest=$work/org.freedesktop.Platform.GL.aurora.yml
sed -e "s/@BRANCH@/$branch/g" -e "s/@COMMIT@/$commit/g" -e "s/@SHA256@/$sha256/g" \
  -e "s|@ARCHIVE@|$archive|g" \
  -e "s/@LIBVA_COMMIT@/$libva_commit/g" -e "s/@LIBVA_SHA256@/$libva_sha256/g" \
  "$here/org.freedesktop.Platform.GL.aurora.yml.in" > "$manifest"
flatpak-builder --arch=aarch64 --disable-rofiles-fuse --force-clean \
  ${AURORA_BUILD_JOBS:+--jobs=$AURORA_BUILD_JOBS} \
  --state-dir="$work/state" "$work/build" "$manifest"
python3 - "$work/build/metadata" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
if '[ExtensionOf]' not in text:
    raise SystemExit('metadata has no [ExtensionOf] group')
lines = [l for l in text.splitlines() if not l.startswith('priority=')]
out = []
for l in lines:
    out.append(l)
    if l == '[ExtensionOf]':
        out.append('priority=10')
open(path, 'w').write('\n'.join(out) + '\n')
PY
# Loaders that still look for aurora_dri.so get the same driver.
dri=$work/build/files/lib/dri
if [[ ! -e $dri/aurora_dri.so ]]; then
  test -f "$dri/asahi_dri.so"
  ln -s asahi_dri.so "$dri/aurora_dri.so"
fi
echo "$commit" > "$work/build/files/.aurora-mesa-commit"
flatpak build-export --runtime --files=files --arch=aarch64 \
  --subject="Aurora Mesa $commit for $branch" "$repo" "$work/build" "$branch"
flatpak build-update-repo "$repo"
# The distribution packages check these against their own pins.
echo "$commit" > "$repo/aurora-mesa-commit.$branch"
echo "$libva_commit" > "$repo/aurora-libva-commit.$branch"
echo "exported org.freedesktop.Platform.GL.aurora/aarch64/$branch from $commit"
