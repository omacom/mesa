/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once
#include "aurora/lib/agx_chip.h"
#include "hk_agx3b_meta_copy_core.h"
#include "drm-uapi/asahi_drm.h"
#include "vulkan/vulkan_core.h"
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

/* Gen9 lossless compression policy across native AGX3B parts
 * (agx_chip_native_agx3(): G15G, G15S, G15C, G16G, and G17P).
 *
 * The compressed Gen9 PBE (write) packet matches Apple's HAL200 StateFields
 * encoder byte-for-byte for GPU-tiled one-layer 2D images, the read
 * descriptor carries the same compression bit and metadata address, and the
 * ZLS control word Apple's Framebuffer builds uses the same load/store
 * compression bits (2/4/6/8), 16-bit depth format bit and metadata stride
 * encoding as Mesa's agx_pack_zls_control. The shapes below are the ones
 * whose every write path in Borealis goes through one of those three units or
 * the libagx_fast_clear metadata kernel:
 *
 *  - Color: single-plane, 1-8 byte texels, 2D (single-layer or arrays), cube
 *    and 3D single-sample, plus 16-byte texels
 *    (R32G32B32A32_{UINT,SINT,SFLOAT}) for single-sample 2D (single-layer,
 *    arrays, and cubemaps), plus 1-8 byte 2x/4x MSAA variants (attachments,
 *    arrays, input attachments, multiview), sharing the Gen9 PBE/texture/AIL
 *    metadata encodings and per-layer compressed resolve split.
 *    Any spilled compressed colour attachment is decompressed in-place before
 *    the render pass via libagx_agx3_decompress /
 *    libagx_reset_compression_metadata (with emrt_texture packed uncompressed
 *    on Gen9).
 *  - R11G11B10F (VK_FORMAT_B10G11R11_UFLOAT_PACK32): single-sample 2D
 *    (single-layer, arrays, cubemaps, any mip count) including lazy-decompressed
 *    COLOR_ATTACHMENT | STORAGE targets. End-of-tile stores go through its own
 *    PBE class (hk_eot_pbe_format()), in-place decompression decodes through
 *    LIBAGX_AGX3_DECOMPRESS_R11G11B10, and transfers use the bit-exact Gen9/Gen10 R11
 *    hybrid raw-subtile / NaN-preserving copy paths in hk_cmd_meta.c. 3D and
 *    MSAA stay plain to keep bit-exact copy semantics.
 *  - 16-byte colour (R32G32B32A32_{UINT,SINT,SFLOAT}): single-sample 2D
 *    (single-layer, arrays, cubemaps), single-level 3D volumes (supported by
 *    hk_g17p_decompress_image_level_supported()), and single-sample 2D/array/
 *    cube lazy-decompressed COLOR_ATTACHMENT | STORAGE targets. Multisampled
 *    16-byte targets stay plain (exceeding AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE).
 *  - Depth/stencil: D16_UNORM, D32_SFLOAT, both planes of D32_SFLOAT_S8_UINT
 *    and D16_UNORM_S8_UINT, and standalone S8_UINT, one level, one sample
 *    (single-layer or arrays, cube-compatible), plus the depth plane at
 *    2x and 4x (one level, plane 0 only, single-layer or arrays). On legacy
 *    G15 kernels (RTKit 2419 / 14.x firmware, without
 *    DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH), only single-sample,
 *    single-layer depth (plane 0, excluding standalone S8_UINT) is compressed;
 *    stencil (plane 1 and standalone S8_UINT), 2x/4x MSAA depth, and layered
 *    depth stay plain to match the kernel's ZLS validation. Multisampled
 *    depth goes through ZLS rather than the colour tilebuffer's background
 *    reload program, so it is unaffected by
 *    AGX_QUIRK_UNCOVERED_TILE_MS_DEFECT. The 2x/4x depth plane excludes
 *    input-attachment use (its S8 plane stays plain); it admits the
 *    feedback-loop usage and sample-location flag zink sets on every depth
 *    attachment, as single-sample depth does. The ZLS unit compresses the S8
 *    stencil plane with the same metadata layout as depth (stencil load/store
 *    compression bits 4/8), it is read through its R8_UINT alias, and its
 *    clears are metadata fast clears. Zink stores GL Z24S8 as D32S8, so these
 *    planes carry every GL depth/stencil buffer's ZLS traffic; buffer uploads
 *    into them take the graphics copy (R32_UINT and R8_UINT PBEs).
 *
 * Images that may be shared with another process or device (external
 * memory, WSI, DRM modifiers) stay plain under this private policy. Colour
 * images are shared compressed only through the GPU_TILED_COMPRESSED
 * modifier contract, see hk_g17p_shared_compression_eligible().
 *
 * Aliasing (VK_IMAGE_CREATE_ALIAS_BIT, which vkd3d-proton sets on every
 * placed resource) is admitted. The layout is a function of the creation
 * parameters, so images created alike and bound to the same memory share
 * body and metadata, as the flag requires. A newly bound image starts with
 * whatever its memory held, metadata included. That is not specific to
 * ALIAS: app memory taken from the BO cache is not zeroed either. Each write
 * path above writes whole 16x16 tiles with their metadata words, so stale
 * words only decide how tiles read that were not written since the contents
 * became undefined, and those texels are undefined anyway. The body has its
 * full uncompressed size, with the metadata after it, so no mode reaches
 * outside the image. Storage images are not admitted: shader stores leave
 * the metadata as it was (hk_image.c).
 *
 * This is the only HAL200 policy: every eligible image is compressed, with no
 * runtime opt-out.
 */

/* Colour formats admitted on G17P: plain single-plane formats of 1-8 bytes
 * whose physical G17P storage equals the API format (no RGB padding) and
 * whose channel class has a bitwise copy view. hk_can_compress() additionally
 * requires ail_can_compress() (renderable, at least 16x16). */
static inline bool
hk_g17p_compression_color_format(VkFormat format)
{
   switch (format) {
   /* 1 byte */
   case VK_FORMAT_R8_UNORM:
   case VK_FORMAT_R8_SNORM:
   case VK_FORMAT_R8_UINT:
   case VK_FORMAT_R8_SINT:
   case VK_FORMAT_R8_SRGB:
   /* 2 bytes */
   case VK_FORMAT_R8G8_UNORM:
   case VK_FORMAT_R8G8_SNORM:
   case VK_FORMAT_R8G8_UINT:
   case VK_FORMAT_R8G8_SINT:
   case VK_FORMAT_R8G8_SRGB:
   case VK_FORMAT_R16_UNORM:
   case VK_FORMAT_R16_SNORM:
   case VK_FORMAT_R16_UINT:
   case VK_FORMAT_R16_SINT:
   case VK_FORMAT_R16_SFLOAT:
   case VK_FORMAT_R5G6B5_UNORM_PACK16:
   case VK_FORMAT_B5G6R5_UNORM_PACK16:
   /* 4 bytes */
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_SNORM:
   case VK_FORMAT_R8G8B8A8_UINT:
   case VK_FORMAT_R8G8B8A8_SINT:
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_SNORM:
   case VK_FORMAT_B8G8R8A8_UINT:
   case VK_FORMAT_B8G8R8A8_SINT:
   case VK_FORMAT_B8G8R8A8_SRGB:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
   case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
   case VK_FORMAT_A8B8G8R8_UINT_PACK32:
   case VK_FORMAT_A8B8G8R8_SINT_PACK32:
   case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
   case VK_FORMAT_A2B10G10R10_UINT_PACK32:
   case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
   case VK_FORMAT_A2R10G10B10_UINT_PACK32:
   /* B10G11R11_UFLOAT_PACK32 is admitted separately in AGX3B and AGX3C private
    * policies (no DRM fourcc for shared modifiers, single-sample non-3D only). */
   case VK_FORMAT_R16G16_UNORM:
   case VK_FORMAT_R16G16_SNORM:
   case VK_FORMAT_R16G16_UINT:
   case VK_FORMAT_R16G16_SINT:
   case VK_FORMAT_R16G16_SFLOAT:
   case VK_FORMAT_R32_UINT:
   case VK_FORMAT_R32_SINT:
   case VK_FORMAT_R32_SFLOAT:
   /* 8 bytes */
   case VK_FORMAT_R16G16B16A16_UNORM:
   case VK_FORMAT_R16G16B16A16_SNORM:
   case VK_FORMAT_R16G16B16A16_UINT:
   case VK_FORMAT_R16G16B16A16_SINT:
   case VK_FORMAT_R16G16B16A16_SFLOAT:
   case VK_FORMAT_R32G32_UINT:
   case VK_FORMAT_R32G32_SINT:
   case VK_FORMAT_R32G32_SFLOAT:
      return true;
   default:
      return false;
   }
}

/* 16-byte colour formats admitted on G17P for single-sample, single-layer 2D
 * private images. Kept separate from hk_g17p_compression_color_format() so
 * 2x MSAA, layered/3D, shared-modifier and M5 policies keep their 1-8 byte
 * format set unchanged. */
static inline bool
hk_g17p_compression_color_format_16b(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R32G32B32A32_UINT:
   case VK_FORMAT_R32G32B32A32_SINT:
   case VK_FORMAT_R32G32B32A32_SFLOAT:
      return true;
   default:
      return false;
   }
}

static inline bool
hk_g17p_compression_depth_format(VkFormat format)
{
   return format == VK_FORMAT_D16_UNORM || format == VK_FORMAT_D32_SFLOAT ||
          format == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

/* Depth/stencil formats admitted on AGX3B / Gen9 (G15G/S/C, G16G, G17P).
 * Covers all single-plane and split ZLS formats: D16_UNORM, D32_SFLOAT,
 * D32_SFLOAT_S8_UINT, D16_UNORM_S8_UINT, and standalone S8_UINT. Kept separate
 * from hk_g17p_compression_depth_format() so AGX3C / Gen10 policies stay
 * unchanged. */
static inline bool
hk_agx3b_compression_depth_stencil_format(VkFormat format)
{
   return hk_g17p_compression_depth_format(format) ||
          format == VK_FORMAT_D16_UNORM_S8_UINT ||
          format == VK_FORMAT_S8_UINT;
}

/* Depth plane formats eligible for 2x/4x MSAA ZLS compression on AGX3B / Gen9.
 * Stencil (standalone S8_UINT or plane 1 of split D/S) stays plain at 2x/4x. */
static inline bool
hk_agx3b_compression_depth_msaa_format(VkFormat format)
{
   return hk_g17p_compression_depth_format(format) ||
          format == VK_FORMAT_D16_UNORM_S8_UINT;
}

/* Whether every Vulkan-supported image-view format in `format`'s Vulkan
 * compatibility class shares the exact same AIL compression channel layout.
 * Under VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT without a VkImageFormatListCreateInfo:
 *  - 8-bit formats: Borealis exposes no R4G4 or scaled/A8 formats, so every
 *    legal view has AGX_CHANNELS_R8.
 *  - 128-bit uncompressed formats: Borealis exposes no 64-bit-channel formats
 *    (and uncompressed images cannot be viewed as block-compressed formats), so
 *    every legal view has AGX_CHANNELS_R32G32B32A32.
 *  - Depth/stencil formats: each is its own singleton compatibility class in
 *    the Vulkan spec. */
static inline bool
hk_format_mutable_class_always_compatible(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R8_UNORM:
   case VK_FORMAT_R8_SNORM:
   case VK_FORMAT_R8_UINT:
   case VK_FORMAT_R8_SINT:
   case VK_FORMAT_R8_SRGB:
   case VK_FORMAT_R32G32B32A32_UINT:
   case VK_FORMAT_R32G32B32A32_SINT:
   case VK_FORMAT_R32G32B32A32_SFLOAT:
   case VK_FORMAT_D16_UNORM:
   case VK_FORMAT_D32_SFLOAT:
   case VK_FORMAT_D32_SFLOAT_S8_UINT:
   case VK_FORMAT_D16_UNORM_S8_UINT:
   case VK_FORMAT_S8_UINT:
      return true;
   default:
      return false;
   }
}

/* Mesa-private WSI image marker (src/vulkan/wsi/wsi_common_private.h). */
#define HK_G17P_WSI_IMAGE_CREATE_INFO_MESA ((VkStructureType)1000001002)

/* Whether plane `plane` of an image created with `info` is compressed on
 * `chip`. There is no opt-out: every eligible HAL200 image takes the
 * compressed path. The generic hk_can_compress() checks (sparse,
 * mutable-format compatibility, ail_can_compress, the AGX-wide nocompress
 * debug flag) still apply. */
static inline bool
hk_hal200_compression_eligible(enum agx_chip chip, uint32_t chip_id,
                               unsigned plane, const VkImageCreateInfo *info,
                               uint64_t kernel_features)
{
   const bool split_ds =
      info && (info->format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
               info->format == VK_FORMAT_D16_UNORM_S8_UINT);
   if (!agx_chip_native_agx3(chip) || !info ||
       (plane != 0 && !(plane == 1 && split_ds)))
      return false;

   /* Keep depth/stencil mip chains plain (ZLS control enables compression per
    * layout rather than per mip level). Single-level depth/stencil 2D, arrays,
    * and cubemaps are admitted below, including D16_UNORM_S8_UINT and
    * standalone S8_UINT.
    *
    * All admitted AGX3B / Gen9 parts (G15G, G15S, G15C, G16G, G17P) share the
    * Gen9 PBE, ZLS, texture, and AIL compression metadata encodings for
    * layered, cube, and 3D colour (1-8B and 16B single-level), single-sample
    * 2D/array/cube B10G11R11_UFLOAT_PACK32, 1-8B 2x/4x MSAA colour, and
    * single-level 1x depth/stencil + 2x/4x depth (single-layer and arrays).
    * Any spilled compressed colour target is decompressed in-place before the
    * render pass by libagx_agx3_decompress / libagx_reset_compression_metadata. */
   (void)chip_id;
   const bool r11g11b10 = info->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32;
   const bool color_16b = hk_g17p_compression_color_format_16b(info->format);
   const bool color_1_8b =
      hk_g17p_compression_color_format(info->format) || r11g11b10;
   const bool color = color_1_8b || color_16b;
   const bool depth = hk_agx3b_compression_depth_stencil_format(info->format);

   /* Shared images keep their plain layout contract. Read each header field
    * by copy: the chain's structures have other types, and Mesa builds with
    * strict aliasing (gcc -O2 dropped the stores of a stack chain). Copy pNext
    * straight into next: through a copied VkBaseInStructure, GCC 16's
    * points-to analysis loses the chain and drops its stores again. */
   for (const void *next = info->pNext; next;) {
      VkStructureType type;
      const void *following;
      memcpy(&type, next, sizeof(type));
      memcpy(&following, (const char *)next + offsetof(VkBaseInStructure, pNext),
             sizeof(following));
      if (type == VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO) {
         VkExternalMemoryImageCreateInfo external;
         memcpy(&external, next, sizeof(external));
         if (external.handleTypes)
            return false;
      }
      if (type == HK_G17P_WSI_IMAGE_CREATE_INFO_MESA)
         return false;
      next = following;
   }

   VkImageCreateFlags allowed_flags =
      VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
      VK_IMAGE_CREATE_ALIAS_BIT |
      VK_IMAGE_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT;
   if ((color || depth) && info->imageType == VK_IMAGE_TYPE_2D)
      allowed_flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
   if (color && !r11g11b10 && info->imageType == VK_IMAGE_TYPE_3D)
      allowed_flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT |
                       VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT;
   /* Zink marks every depth attachment sample-location compatible, including
    * single-sample images. This changes sample-location tracking, not the
    * depth plane's storage class. The one-sample restriction below remains.
    * Refusing the flag also makes the host-copy performance query advertise
    * a plain device layout, so zink adds HOST_TRANSFER and keeps depth plain.
    */
   if (depth)
      allowed_flags |= VK_IMAGE_CREATE_SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT;
   /* Only usages whose every access goes through the texture unit, a PBE or
    * ZLS. Storage and host-transfer access is raw; feedback loops read what
    * is being written; video, shading-rate and density-map units have their
    * own (unknown) compression contracts. */
   VkImageUsageFlags allowed_usage =
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;

   /* Zink depth feedback reads use the depth plane's ZLS layout. Color
    * feedback keeps the plain layout required by texture barriers. */
   if (depth)
      allowed_usage |= VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;

   const bool multisampled = info->samples != VK_SAMPLE_COUNT_1_BIT;
   const bool three_d = info->imageType == VK_IMAGE_TYPE_3D;
   if (!color) {
      /* Legacy G15 kernels (g15 on M3 Pro/Max and m3 on M3 base, running
       * RTKit 2419 / 14.x firmware — native G15 without
       * DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH) reject compressed stencil
       * (stencil.comp_base/comp_stride != 0) and reject compressed depth
       * whenever layers != 1 or samples != 1 (EOPNOTSUPP / ENOTSUPP). Keep
       * plane 1 (S8), standalone S8_UINT, multisampled depth, and layered depth
       * plain on those kernels while retaining single-sample, single-layer
       * compressed depth (D16, D32, and plane 0 of D32S8/D16S8). G15 on 27.2
       * firmware (the g16 runtime, which reports COMPUTE_TI_SPILL_LAUNCH) and
       * all other native AGX3B chips accept all Gen9 ZLS compression layouts. */
      const bool legacy_g15_zls =
         agx_chip_native_g15(chip) &&
         !(kernel_features & DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH);
      if (legacy_g15_zls &&
          (plane != 0 || info->format == VK_FORMAT_S8_UINT))
         return false;

      /* 2x/4x depth goes through ZLS (agx_pack_zls_control), sampled texture
       * reads/resolves, and graphics copies (hk_copy_requires_gfx), never the
       * colour tilebuffer's background reload program, so it is unaffected by
       * AGX_QUIRK_UNCOVERED_TILE_MS_DEFECT across native HAL200. Plane 0 is
       * verified lossless on M4 (G16G) and A18 Pro (G17P); 2x depth was also
       * measured on M4 Pro / M4 Max (G17P). The S8 plane stays plain.
       *
       * Zink gives every depth attachment feedback-loop usage and the
       * sample-location flag, so excluding them leaves every GL multisampled
       * depth buffer plain. Neither changes how the plane is stored: the
       * compression is lossless over the stored sample values, which custom
       * sample locations only choose where to evaluate, and a feedback-loop
       * read samples the plane through the texture unit, which already reads
       * compressed 2x/4x depth. Input attachments stay excluded. */
      const bool depth_ms =
         !legacy_g15_zls && plane == 0 &&
         (info->samples == VK_SAMPLE_COUNT_2_BIT ||
          info->samples == VK_SAMPLE_COUNT_4_BIT) &&
         hk_agx3b_compression_depth_msaa_format(info->format) &&
         !(info->usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT);
      /* Single-level depth arrays across native HAL200 (single-sample both
       * planes, including cube-compatible single-sample depth arrays, and
       * 2x/4x MSAA plane 0). Every access to one layer addresses its metadata
       * at compression_layer_stride_B: ZLS (with the metadata layer stride
       * for layered and single-face rendering), the metadata fast clear, and
       * the Gen9 texture and PBE descriptors. The graphics copies, uploads
       * and blits split into single-layer passes (hk_cmd_meta.c). */
      const bool depth_array =
         !legacy_g15_zls && (info->samples == VK_SAMPLE_COUNT_1_BIT || depth_ms) &&
         info->mipLevels == 1 && depth;
      if (info->imageType != VK_IMAGE_TYPE_2D || info->extent.depth != 1 ||
          !info->arrayLayers || (info->arrayLayers != 1 && !depth_array) ||
          (info->samples != VK_SAMPLE_COUNT_1_BIT && !depth_ms) ||
          ((info->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
           (multisampled || info->extent.width != info->extent.height ||
            info->arrayLayers % 6)) ||
          info->tiling != VK_IMAGE_TILING_OPTIMAL || info->mipLevels < 1 ||
          (info->flags & ~allowed_flags) || (info->usage & ~allowed_usage) ||
          info->extent.width < 16 || info->extent.height < 16)
         return false;

      return depth && info->mipLevels == 1;
   }

   /* Multisampled 16-byte targets exceed the AGX3B uncovered-tile MSAA reload
    * bound (AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE). Single-level 3D
    * 16-byte targets decompress per-slice via hk_g17p_decompress_image_level_supported().
    * B10G11R11 stays on single-sample 2D/array/cube shapes so every transfer
    * goes through the bit-exact Gen9/Gen10 R11 copy path. */
   if (color_16b && multisampled)
      return false;
   if (r11g11b10 && (three_d || multisampled))
      return false;

   if ((info->imageType != VK_IMAGE_TYPE_2D && !three_d) ||
       !info->extent.depth || !info->arrayLayers ||
       (three_d ? (info->arrayLayers != 1 || multisampled)
                : info->extent.depth != 1) ||
       (multisampled &&
        ((info->samples != VK_SAMPLE_COUNT_2_BIT &&
          info->samples != VK_SAMPLE_COUNT_4_BIT) ||
         info->mipLevels != 1)) ||
       ((info->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
        (multisampled || info->extent.width != info->extent.height ||
         info->arrayLayers % 6)) ||
       info->tiling != VK_IMAGE_TILING_OPTIMAL || info->mipLevels < 1 ||
       (info->flags & ~allowed_flags) || (info->usage & ~allowed_usage) ||
       info->extent.width < 16 || info->extent.height < 16) {
      return false;
   }

   if (three_d && info->mipLevels != 1)
      return false;

   /* An RGBA8/BGRA8 UNORM mip chain the application never renders to is
    * written only by uploads and mip blits. A plain image takes each
    * upload as one raw compute copy and each mip level as a raw compute
    * dispatch (hk_g17p_compute_blit). A compressed one takes each upload
    * as a render pass, since G17P has no compute store that writes
    * compressed tiles, and its mips through hk_g17p_compressed_blit.
    * For small images the render passes dominate: 200 128x128 textures
    * uploaded and mipmapped in one command buffer took 2.6 times as
    * long compressed. From the size where a render pass also beats
    * compute for a mip level (HK_G17P_MIP_PBE_MIN_TEXELS), compression
    * wins: on the A18 Pro a 2048x2048 texture uploads in 0.55-0.64 of
    * the time, generates its mips in 0.40-0.57 and samples in
    * 0.69-0.84. Keep only the small ones plain. Images that are also
    * attachments are compressed at any size.
    *
    * The same holds without mips and for every compressed colour format:
    * each upload into a compressed image is a render pass. On the M4 Max
    * (T6041) an R8 130x130 texture taking 64 tile uploads per command
    * buffer (aurora-tilesubmit, a glyph-cache pattern) spent 1.37 ms per
    * submit compressed against 34 us plain. */
   if (!(info->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                        VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
                        VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)) &&
       !hk_mip_level_through_pbe(chip, info->extent.width,
                                 info->extent.height))
      return false;
   return true;
}

/* HAL200 compression policy without a specific chip id: admits all
 * architectural HAL200 shapes uniformly across G16G and G17P (M4, A18 Pro,
 * M4 Pro, and M4 Max). */
static inline bool
hk_g17p_compression_eligible(enum agx_chip chip, unsigned plane,
                             const VkImageCreateInfo *info)
{
   return hk_hal200_compression_eligible(chip, 0, plane, info, 0);
}

/* Gen9/G17P lazy-decompressed colour render-target + storage compression:
 * admits single-sample 2D / 2D-array (and cube-compatible) 1-8 byte colour
 * images carrying BOTH COLOR_ATTACHMENT_BIT and STORAGE_BIT. Render passes
 * and sampled views keep compressed PBE / texture descriptors; storage views
 * pack uncompressed PBE + ro_storage texture descriptors and lazily decompress
 * compressed tiles in place (libagx_agx3_decompress) only when transitioned to
 * storage usage or before a storage-image shader runs.
 *
 * Kept separate from hk_hal200_compression_eligible() so the pure non-storage
 * policy contract stays untouched. */
static inline bool
hk_g17p_storage_rt_compression_eligible(enum agx_chip chip, unsigned plane,
                                        const VkImageCreateInfo *info)
{
   if (!agx_chip_native_agx3(chip) || plane != 0 || !info)
      return false;

   for (const void *next = info->pNext; next;) {
      VkStructureType type;
      const void *following;
      memcpy(&type, next, sizeof(type));
      memcpy(&following, (const char *)next + offsetof(VkBaseInStructure, pNext),
             sizeof(following));
      if (type == VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO) {
         VkExternalMemoryImageCreateInfo external;
         memcpy(&external, next, sizeof(external));
         if (external.handleTypes)
            return false;
      }
      if (type == HK_G17P_WSI_IMAGE_CREATE_INFO_MESA ||
          type == VK_STRUCTURE_TYPE_IMAGE_SWAPCHAIN_CREATE_INFO_KHR)
         return false;
      next = following;
   }

   if (!hk_g17p_compression_color_format(info->format) &&
       !hk_g17p_compression_color_format_16b(info->format) &&
       info->format != VK_FORMAT_B10G11R11_UFLOAT_PACK32)
      return false;

   /* Exclude VK_IMAGE_CREATE_ALIAS_BIT on Gen9: an aliased storage-RT image
    * can be overwritten via an uncompressed storage PBE after a no-init
    * VkMemoryBarrier2 without an UNDEFINED transition, leaving stale aliased
    * compression metadata behind. Descriptor-buffer capture/replay does not
    * alter non-sparse image layout. */
   const VkImageCreateFlags allowed_flags =
      VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
      VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
      VK_IMAGE_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT;
   const VkImageUsageFlags required_usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
   const VkImageUsageFlags allowed_usage =
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;

   if ((info->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
       (info->extent.width != info->extent.height || info->arrayLayers % 6))
      return false;

   return info->imageType == VK_IMAGE_TYPE_2D && info->extent.depth == 1 &&
          info->arrayLayers >= 1 && info->mipLevels >= 1 &&
          info->samples == VK_SAMPLE_COUNT_1_BIT &&
          info->tiling == VK_IMAGE_TILING_OPTIMAL &&
          !(info->flags & ~allowed_flags) &&
          (info->usage & required_usage) == required_usage &&
          !(info->usage & ~allowed_usage) &&
          info->extent.width >= 16 && info->extent.height >= 16;
}

/* Whether an AGX3 chip shares single-level colour images compressed through
 * DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED (native AGX3B/Gen9 or HAL300/Gen10:
 * M5 and G18G). */
static inline bool
hk_chip_shared_compression_supported(enum agx_chip chip)
{
   return agx_chip_agx3_path(chip);
}

/* Whether shader storage-image stores through a Gen10 compressed PBE
 * descriptor are qualified to merge into compressed tiles and maintain
 * compression metadata (all Gen10 / HAL300 parts: M5 and G18G). Keep image
 * creation (hk_m5_storage_compression_eligible), shared-modifier storage
 * (hk_m5_shared_storage_compression_supported) and compute meta blits
 * (hk_agx3_gen10_mip_blit_supported) on this single gate so they cannot drift
 * apart. */
static inline bool
hk_chip_supports_compressed_storage_pbe(enum agx_chip chip)
{
   return agx_chip_descriptor_generation(chip) == AGX_DESCRIPTOR_GENERATION_10;
}

/* Non-atomic colour swapchain/shared formats whose shader storage stores go
 * through Gen10 compressed storage PBE on M5 while maintaining the identical
 * single-plane AIL_LAYOUT_POLICY_M5 compressed layout for DMA-BUF sharing. */
static inline bool
hk_m5_shared_storage_compression_format(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_SRGB:
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
   case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
   case VK_FORMAT_R16G16B16A16_SFLOAT:
      return true;
   default:
      return false;
   }
}

static inline bool
hk_m5_shared_storage_compression_supported(enum agx_chip chip, VkFormat format)
{
   return hk_chip_supports_compressed_storage_pbe(chip) &&
          hk_m5_shared_storage_compression_format(format);
}

/* HAL200 and M5 colour images shared through
 * DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED.
 *
 * The modifier is the sharing contract. With one level, one layer and one
 * sample, the HAL200 (legacy AIL policy) compressed allocation is a function of
 * the format's block size and the extent alone: GPU tiling, the image, then
 * its metadata, in one memory plane. The M5 allocation (AIL_LAYOUT_POLICY_M5
 * and its metadata, one memory plane) is too. Exporter and importer therefore derive
 * the same layout, and import already follows the modifier through
 * hk_map_compression(). The packets that read and write it are the ones the
 * private policy above uses for single-level colour images: the compressed
 * 2D PBE (end-of-tile stores, meta copies and uploads, and on M5 non-atomic
 * Gen10 compressed storage PBE stores for hk_m5_shared_storage_compression_format())
 * and the compressed texture descriptor, with clears through the metadata fast
 * clear.
 *
 * The shape is the private colour policy's restricted to one level, without
 * its exclusion of external memory and WSI images and without a
 * colour-attachment requirement: hk_image_init() makes every transfer
 * destination renderable, so a swapchain image written only by blits or
 * copies also takes the compressed PBE. WSI creates every swapchain image
 * with ALIAS; aliasing images of identical parameters derive the same
 * layout. Host-transfer usage stays excluded everywhere, and storage usage
 * stays excluded outside hk_m5_shared_storage_compression_supported().
 * Feedback-loop usage is accepted on import only (zink adds it to every
 * imported render-target dma-buf) and never chosen at allocation
 * (hk_can_compress() refuses it). hk_image.c adds the PBE store-class check.
 */
static inline bool
hk_g17p_shared_compression_shape(enum agx_chip chip, VkFormat format,
                                 VkImageType type, VkImageCreateFlags flags,
                                 VkImageUsageFlags usage)
{
   const VkImageCreateFlags allowed_flags =
      VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
      VK_IMAGE_CREATE_ALIAS_BIT |
      VK_IMAGE_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT;
   VkImageUsageFlags allowed_usage =
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;

   if (hk_m5_shared_storage_compression_supported(chip, format))
      allowed_usage |= VK_IMAGE_USAGE_STORAGE_BIT;

   return hk_chip_shared_compression_supported(chip) &&
          type == VK_IMAGE_TYPE_2D &&
          !(flags & ~allowed_flags) && !(usage & ~allowed_usage) &&
          hk_g17p_compression_color_format(format);
}

static inline bool
hk_g17p_shared_compression_eligible(enum agx_chip chip, unsigned plane,
                                    const VkImageCreateInfo *info)
{
   return plane == 0 && info &&
          info->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
          hk_g17p_shared_compression_shape(chip, info->format,
                                           info->imageType, info->flags,
                                           info->usage) &&
          info->extent.depth == 1 && info->mipLevels == 1 &&
          info->arrayLayers == 1 && info->samples == VK_SAMPLE_COUNT_1_BIT &&
          info->extent.width >= 16 && info->extent.height >= 16;
}

/* Zeroed memory reads as zero through the image's compression: zero
 * metadata over zero tiles. On M5 every compressed layout reads back zero
 * from memory that held clears and arbitrary data before it was zeroed:
 * colour and depth formats, mipmapped, layered and MSAA images.
 * On AGX2 and Gen9/HAL200 zeroed compression metadata does not decode as zero,
 * so transitions out of VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT initialize
 * compressed metadata to solid zero (brl_discard_init_record()). */
static inline bool
hk_chip_zeroed_compression_reads_zero(enum agx_chip chip)
{
   return agx_chip_descriptor_generation(chip) == AGX_DESCRIPTOR_GENERATION_10;
}

/* M5 lossless compression of colour render targets.
 *
 * The Gen10 compressed PBE (write) packet and texture (read) descriptor are
 * native-verified for GPU-tiled one-layer 2D images (byte-identical to
 * the native M5 PBE and texture descriptor encoders); the layered forms (2D
 * arrays, cube maps and single-level 3D) set the array or 3D dimension and
 * the page-aligned layers bit on the same packet (agx_pbe_agx3_core.c). The
 * allocation is the measured M5 layout with its metadata
 * (AIL_LAYOUT_POLICY_M5). Every write of such an image then goes through the
 * PBE: end-of-tile stores, and the graphics meta paths hk_xfer_copyimage2()
 * and the buffer uploads take for a compressed destination (the raw tiled
 * copiers refuse one).
 *
 * Admitted, at one sample:
 *  - the G17P colour formats (1-8 byte texels) as 2D images of any mip count
 *    (one-byte mip chains on the 2 KiB compressed-level alignment of
 *    AIL_LAYOUT_POLICY_M5), 2D arrays of any mip count, cube maps, and
 *    single-level 3D volumes;
 *  - the 16-byte formats (R32G32B32A32_{UINT,SINT,SFLOAT}) as one-layer 2D
 *    images. An eight-target pass spills some of them, and
 *    hk_begin_rendering() decompresses a spilled one in place with
 *    libagx_agx3_decompress at its 16x8 metadata tile (ail_metadata_tile()).
 * Each needs a colour attachment or a transfer destination (which
 * hk_image_init() makes renderable, so its uploads take the PBE path like an
 * attachment's: sampled textures, as native compresses them), and otherwise
 * only sampled, input-attachment and transfer usages. Shared images (external
 * memory, WSI) stay plain.
 *
 * VK_IMAGE_CREATE_ALIAS_BIT is admitted here and by the depth policy below.
 * Vulkan defines aliased contents only between images of identical creation
 * parameters, which this policy maps to the same layout, metadata included,
 * so placed aliases agree on every M5 part. The other form of ALIAS, a
 * single-plane image sharing a plane of a multi-planar image, requires
 * VK_IMAGE_CREATE_DISJOINT_BIT on both images; that flag stays refused, so
 * such an image keeps the plain layout of the plane it aliases. Sparse
 * flags stay refused.
 *
 * Every level of a compressed mip chain is described by the level-0 surface
 * and metadata addresses plus the level fields, in the PBE and
 * texture packets alike, as native does; the hardware finds the
 * level, so AIL_LAYOUT_POLICY_M5's per-level metadata placement must be the
 * hardware's.
 */
static inline bool
hk_m5_color_compression_eligible(enum agx_chip chip, unsigned plane,
                                 const VkImageCreateInfo *info)
{
   if (!agx_chip_hal300_path(chip) || plane != 0 || !info)
      return false;

   /* Read the chain as hk_g17p_compression_eligible() does. */
   for (const void *next = info->pNext; next;) {
      VkStructureType type;
      const void *following;
      memcpy(&type, next, sizeof(type));
      memcpy(&following, (const char *)next + offsetof(VkBaseInStructure, pNext),
             sizeof(following));
      if (type == VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO) {
         VkExternalMemoryImageCreateInfo external;
         memcpy(&external, next, sizeof(external));
         if (external.handleTypes)
            return false;
      }
      if (type == HK_G17P_WSI_IMAGE_CREATE_INFO_MESA)
         return false;
      next = following;
   }

   /* B10G11R11_UFLOAT_PACK32 too on M5, unlike G17P and G18G: M5 keeps the
    * tile word as a packed float and stores it through the format's own class
    * (agx_rg11b10_tile_is_packed_float()), preserving NaN and infinity. G18G
    * stores R11G11B10 EOT through R32_UINT (hk_g17p_store_class_matches()). */
   const bool color_1_8b = hk_g17p_compression_color_format(info->format) ||
                           (agx_chip_g17_m5(chip) &&
                            info->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32);
   const bool color_16b = hk_g17p_compression_color_format_16b(info->format);
   if (!color_1_8b && !color_16b)
      return false;

   const bool three_d = info->imageType == VK_IMAGE_TYPE_3D;
   /* 3D images cannot use libagx_agx3_decompress / per-slice metadata reset,
    * which B10G11R11 requires to keep bit-exact copy semantics for NaN
    * payloads. */
   if (three_d && (color_16b || info->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32))
      return false;
   if (color_16b && info->arrayLayers != 1)
      return false;

   VkImageCreateFlags allowed_flags =
      VK_IMAGE_CREATE_ALIAS_BIT |
      VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
      VK_IMAGE_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT;
   if (color_1_8b && info->imageType == VK_IMAGE_TYPE_2D)
      allowed_flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
   if (color_1_8b && three_d)
      allowed_flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT |
                       VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT;
   const VkImageUsageFlags allowed_usage =
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;

   if ((info->imageType != VK_IMAGE_TYPE_2D && !three_d) ||
       !info->extent.depth || !info->arrayLayers || !info->mipLevels ||
       (three_d ? (info->arrayLayers != 1 || info->mipLevels != 1)
                : info->extent.depth != 1) ||
       ((info->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
        (info->extent.width != info->extent.height ||
         info->arrayLayers % 6)))
      return false;

   return info->samples == VK_SAMPLE_COUNT_1_BIT &&
          info->tiling == VK_IMAGE_TILING_OPTIMAL &&
          !(info->flags & ~allowed_flags) &&
          (info->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT)) &&
          !(info->usage & ~allowed_usage) && info->extent.width >= 16 &&
          info->extent.height >= 16;
}

/* Multisample colour formats with a qualified compressed metadata shape:
 * 8-byte RGBA16 (SFLOAT/UNORM/SNORM) and 4-byte RGBA8/BGRA8/A2B10G10R10/
 * R16G16F/R32F formats. B10G11R11_UFLOAT compression is qualified only for
 * single-sample images. */
static inline bool
hk_m5_msaa_color_compression_format(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R16G16B16A16_SFLOAT:
   case VK_FORMAT_R16G16B16A16_UNORM:
   case VK_FORMAT_R16G16B16A16_SNORM:
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_SNORM:
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_SRGB:
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
   case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
   case VK_FORMAT_R16G16_SFLOAT:
   case VK_FORMAT_R32_SFLOAT:
      return true;
   default:
      return false;
   }
}

/* Qualified multisample metadata shapes. Placed aliasing (ALIAS_BIT, used by
 * vkd3d-proton on every placed resource) maps identical creation parameters to
 * identical layout and metadata, just as single-sample M5 colour does; a
 * mutable format is admitted only with a view format list limited to the
 * qualified MSAA formats. hk_can_compress() also checks channel compatibility.
 *
 * INPUT_ATTACHMENT_BIT is safe on M5 (unlike G17P): M5's 64 KiB tilebuffer
 * holds 64 B/sample at 4x MSAA (all 8 max targets x <= 8 B fit without
 * spilling), and hk_resident_attachments() pins every compressed MSAA colour
 * attachment first in the tilebuffer so an MRT mix with wider uncompressed
 * attachments spills the uncompressed targets instead. Same-pass input reads
 * therefore read the resident tilebuffer, and separate-pass reads decode
 * through the Gen10 compressed MSAA texture descriptor.
 */
static inline bool
hk_m5_msaa_color_compression_eligible(enum agx_chip chip, unsigned plane,
                                     const VkImageCreateInfo *info)
{
   const VkImageCreateFlags allowed_flags =
      VK_IMAGE_CREATE_ALIAS_BIT |
      VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
      VK_IMAGE_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT;
   const VkImageUsageFlags allowed_usage =
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;

   if (!agx_chip_hal300_path(chip) || plane != 0 || !info)
      return false;

   /* Replay data does not affect the layout of non-sparse images. */
   const VkStructureType replay_type =
      VK_STRUCTURE_TYPE_OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT;
   const VkImageFormatListCreateInfo *format_list = NULL;
   for (const void *next = info->pNext; next;) {
      VkStructureType type;
      const void *following;
      memcpy(&type, next, sizeof(type));
      memcpy(&following, (const char *)next + offsetof(VkBaseInStructure, pNext),
             sizeof(following));
      if (type == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
         format_list = next;
      } else if (type == VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO) {
         VkExternalMemoryImageCreateInfo external;
         memcpy(&external, next, sizeof(external));
         if (external.handleTypes)
            return false;
      } else if (type != replay_type) {
         return false;
      }
      next = following;
   }

   if (info->flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) {
      if (!format_list || !format_list->viewFormatCount)
         return false;

      for (unsigned i = 0; i < format_list->viewFormatCount; ++i) {
         VkFormat view = format_list->pViewFormats[i];
         if (view != VK_FORMAT_UNDEFINED &&
             !hk_m5_msaa_color_compression_format(view))
            return false;
      }
   }

   return !(info->flags & ~allowed_flags) &&
          info->imageType == VK_IMAGE_TYPE_2D &&
          info->extent.depth == 1 && info->extent.width >= 16 &&
          info->extent.height >= 16 && info->arrayLayers == 1 &&
          info->mipLevels == 1 &&
          hk_m5_msaa_color_compression_format(info->format) &&
          (info->samples == VK_SAMPLE_COUNT_2_BIT ||
           info->samples == VK_SAMPLE_COUNT_4_BIT) &&
          info->tiling == VK_IMAGE_TILING_OPTIMAL &&
          (info->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
          !(info->usage & ~allowed_usage);
}

/* Storage compression bit of the R16 UNORM, SNORM, UINT and SINT
 * storage images (hk_m5_storage_compression_eligible() in hk_image.c).
 *
 * It is clear in the default, so these images stay plain. A single-channel
 * 16-bit texel saves little bandwidth compressed, while every shader store
 * merges into a compressed tile and every read decodes one. Images of this
 * class are typically small screen-space targets that a shader writes and
 * a later pass samples many times per pixel (Cyberpunk 2077's screen-space
 * reflection march point-samples a 640x400 R16_UNORM image about a hundred
 * times per pixel), and sampling a compressed image of this class that
 * heavily is slow on this GPU. R16F (bit 2) is a separate class and keeps
 * compressing. */
#define HK_M5_STORAGE_R16 (1u << 10)
/* Page-aligned 2D arrays and cube maps (1-8 byte texels,
 * <= HK_M5_STORE_MAX_SLICES layers) with Gen10 compressed storage PBE
 * (single-level on 3D-lowered parts; mipmapped B10G11R11_UFLOAT_PACK32 on
 * parts with agx_chip_m5_layer_operand()). */
#define HK_M5_STORAGE_LAYERED (1u << 15)

/* Every M5 storage compression class (bits 0-15), less R16. */
#define HK_M5_STORAGE_COMPRESSION_DEFAULT (0xffffu & ~HK_M5_STORAGE_R16)

/* M5 lossless compression of depth attachments.
 *
 * The native HAL300 framebuffer setup sets ZLS control bits 2 and
 * 6 exactly when the attached depth level has compression metadata, bits 4
 * and 8 for stencil metadata and bit 26 for Depth16Unorm, and programs the
 * metadata address and its cache-line layer stride beside the surface: the
 * encoding agx_pack_zls_control() and hk's render setup already produce.
 * Depth is read through the same Gen10 texture descriptor as colour, and the
 * copy paths write it through its R16/R32_UINT colour alias with the
 * compressed PBE.
 *
 * Admitted: D16_UNORM, D32_SFLOAT and both planes of D32_SFLOAT_S8_UINT
 * (stencil is read through its R8_UINT alias and copied through the same
 * graphics path), one mip, one sample (single-layer and layered 2D arrays,
 * cube-compatible ones included), a depth attachment, and otherwise only
 * sampled, input-attachment, feedback-loop and transfer usages. A cube map
 * is a six-layer array to every writer (ZLS renders one face at a time) and
 * its cube views read through the same Gen10 texture descriptor as colour
 * cube maps, which this file's colour policy already compresses; vkd3d-proton
 * marks every square D3D12 depth array of six or more layers cube
 * compatible. Zink marks its depth attachments sample-location compatible
 * and feedback-loop capable, which changes neither. Shared images (external
 * memory, WSI) stay plain.
 */
static inline bool
hk_m5_depth_compression_eligible(enum agx_chip chip, unsigned plane,
                                 const VkImageCreateInfo *info)
{
   if (!agx_chip_hal300_path(chip) || !info ||
       (plane != 0 && !(plane == 1 &&
                        info->format == VK_FORMAT_D32_SFLOAT_S8_UINT)))
      return false;

   /* G18G (AGX3D) render admission rejects compressed D16_UNORM
    * (Depth(ZlsFields)) and single-layer compressed stencil transfer
    * (StencilTransfer on D32_SFLOAT_S8_UINT plane 1; multi-layer images can
    * still be rendered one layer at a time). Keep D32_SFLOAT (including
    * plane 0 of D32_SFLOAT_S8_UINT) compressed while leaving D16_UNORM and
    * stencil plane 1 plain on G18G. */
   if (agx_chip_is_agx3d(chip) &&
       (info->format == VK_FORMAT_D16_UNORM || plane == 1))
      return false;

   /* Read the chain as hk_g17p_compression_eligible() does. */
   for (const void *next = info->pNext; next;) {
      VkStructureType type;
      const void *following;
      memcpy(&type, next, sizeof(type));
      memcpy(&following, (const char *)next + offsetof(VkBaseInStructure, pNext),
             sizeof(following));
      if (type == VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO) {
         VkExternalMemoryImageCreateInfo external;
         memcpy(&external, next, sizeof(external));
         if (external.handleTypes)
            return false;
      }
      if (type == HK_G17P_WSI_IMAGE_CREATE_INFO_MESA)
         return false;
      next = following;
   }

   const VkImageCreateFlags allowed_flags =
      VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
      VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
      VK_IMAGE_CREATE_SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT |
      VK_IMAGE_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT;
   const VkImageUsageFlags allowed_usage =
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;

   if ((info->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
       (info->extent.width != info->extent.height || info->arrayLayers % 6))
      return false;

   return info->imageType == VK_IMAGE_TYPE_2D && info->extent.depth == 1 &&
          info->mipLevels == 1 &&
          info->samples == VK_SAMPLE_COUNT_1_BIT &&
          info->tiling == VK_IMAGE_TILING_OPTIMAL &&
          !(info->flags & ~allowed_flags) &&
          (info->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
          !(info->usage & ~allowed_usage) && info->extent.width >= 16 &&
          info->extent.height >= 16 &&
          hk_g17p_compression_depth_format(info->format);
}

/* Stage-one experiment: native ZLS plus texture reads, no PBE destination.
 * The capability is advertised only by an explicitly enabled private kernel.
 * Transfer/image-copy and additional image semantics require separate gates.
 */
static inline bool
hk_m5_depth_msaa_compression_eligible(enum agx_chip chip, unsigned plane,
                                     const VkImageCreateInfo *info,
                                     uint64_t kernel_features)
{
   const uint64_t capability = DRM_ASAHI_FEATURE_M5_DEPTH_MSAA_COMPRESSION;
   const VkImageUsageFlags allowed_usage =
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   /* The stencil plane of D32_SFLOAT_S8_UINT compresses with depth where the
    * kernel admits compressed multisample stencil. */
   const bool plane_ok =
      plane == 0 ||
      (plane == 1 && info && info->format == VK_FORMAT_D32_SFLOAT_S8_UINT &&
       (kernel_features & DRM_ASAHI_FEATURE_M5_STENCIL_MSAA_COMPRESSION));
   return (kernel_features & capability) &&
          agx_chip_hal300_path(chip) && plane_ok && info && !info->pNext &&
          info->imageType == VK_IMAGE_TYPE_2D && info->extent.depth == 1 &&
          info->arrayLayers == 1 && info->mipLevels == 1 &&
          (info->samples == VK_SAMPLE_COUNT_2_BIT ||
           info->samples == VK_SAMPLE_COUNT_4_BIT) &&
          info->tiling == VK_IMAGE_TILING_OPTIMAL && info->flags == 0 &&
          (info->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
          !(info->usage & ~allowed_usage) && info->extent.width >= 16 &&
          info->extent.height >= 16 &&
          (info->format == VK_FORMAT_D32_SFLOAT ||
           info->format == VK_FORMAT_D32_SFLOAT_S8_UINT);
}

/* Private transfer qualification: preserve the stage-one shape and capability
 * checks while admitting only the complete DS/sampled/transfer usage set.
 * Stencil stays plain; its sole permitted extension excludes sampled usage.
 */
static inline bool
hk_m5_depth_msaa_transfer_eligible(enum agx_chip chip, unsigned plane,
                                  const VkImageCreateInfo *info,
                                  uint64_t kernel_features)
{
   const VkImageUsageFlags usage =
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   if (!info || info->usage != usage)
      return false;

   if (info->pNext) {
      VkBaseInStructure extension;
      memcpy(&extension, info->pNext, sizeof(extension));
      if (info->format != VK_FORMAT_D32_SFLOAT_S8_UINT ||
          extension.sType != VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO ||
          extension.pNext)
         return false;
      VkImageStencilUsageCreateInfo stencil;
      memcpy(&stencil, info->pNext, sizeof(stencil));
      if (stencil.stencilUsage != (usage & ~VK_IMAGE_USAGE_SAMPLED_BIT))
         return false;
   }

   VkImageCreateInfo base = *info;
   base.pNext = NULL;
   base.usage &= ~(VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT);
   return hk_m5_depth_msaa_compression_eligible(chip, plane, &base,
                                                kernel_features);
}
