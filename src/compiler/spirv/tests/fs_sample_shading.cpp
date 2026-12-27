/*
 * Copyright © 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "helpers.h"

class FsSampleShading : public spirv_test {
protected:
   FsSampleShading()
   {
      spirv_caps.FragmentBarycentricKHR = true;
      spirv_caps.SampleRateShading = true;
   }
};

/* BaryCoordKHR is a system value: decorated with Sample, it enables sample
 * shading like a Sample-decorated input does.
 */
TEST_F(FsSampleShading, sample_barycentric)
{
   /*
                  OpCapability Shader
                  OpCapability SampleRateShading
                  OpCapability FragmentBarycentricKHR
                  OpExtension "SPV_KHR_fragment_shader_barycentric"
                  OpMemoryModel Logical GLSL450
                  OpEntryPoint Fragment %main "main" %bary %o
                  OpExecutionMode %main OriginUpperLeft
                  OpDecorate %bary BuiltIn BaryCoordKHR
                  OpDecorate %bary Sample
                  OpDecorate %o Location 0
          %void = OpTypeVoid
             %3 = OpTypeFunction %void
         %float = OpTypeFloat 32
       %v3float = OpTypeVector %float 3
   %_ptr_Input_v3float = OpTypePointer Input %v3float
          %bary = OpVariable %_ptr_Input_v3float Input
   %_ptr_Output_v3float = OpTypePointer Output %v3float
             %o = OpVariable %_ptr_Output_v3float Output
          %main = OpFunction %void None %3
             %5 = OpLabel
             %6 = OpLoad %v3float %bary
                  OpStore %o %6
                  OpReturn
                  OpFunctionEnd
    */
   static const uint32_t words[] = {
      0x07230203, 0x00010500, 0x00070000, 0x0000000c, 0x00000000, 0x00020011,
      0x00000001, 0x00020011, 0x00000023, 0x00020011, 0x000014a4, 0x000a000a,
      0x5f565053, 0x5f52484b, 0x67617266, 0x746e656d, 0x6168735f, 0x5f726564,
      0x79726162, 0x746e6563, 0x00636972, 0x0003000e, 0x00000000, 0x00000001,
      0x0007000f, 0x00000004, 0x00000001, 0x6e69616d, 0x00000000, 0x00000002,
      0x00000003, 0x00030010, 0x00000001, 0x00000007, 0x00040047, 0x00000002,
      0x0000000b, 0x000014a6, 0x00030047, 0x00000002, 0x00000011, 0x00040047,
      0x00000003, 0x0000001e, 0x00000000, 0x00020013, 0x00000004, 0x00030021,
      0x00000005, 0x00000004, 0x00030016, 0x00000006, 0x00000020, 0x00040017,
      0x00000007, 0x00000006, 0x00000003, 0x00040020, 0x00000008, 0x00000001,
      0x00000007, 0x0004003b, 0x00000008, 0x00000002, 0x00000001, 0x00040020,
      0x00000009, 0x00000003, 0x00000007, 0x0004003b, 0x00000009, 0x00000003,
      0x00000003, 0x00050036, 0x00000004, 0x00000001, 0x00000000, 0x00000005,
      0x000200f8, 0x0000000a, 0x0004003d, 0x00000007, 0x0000000b, 0x00000002,
      0x0003003e, 0x00000003, 0x0000000b, 0x000100fd, 0x00010038,
   };

   get_nir(sizeof(words) / sizeof(words[0]), words, MESA_SHADER_FRAGMENT);
   ASSERT_NE(shader, nullptr);
   EXPECT_TRUE(shader->info.fs.uses_sample_shading);
}

TEST_F(FsSampleShading, pixel_barycentric)
{
   /*
                  OpCapability Shader
                  OpCapability SampleRateShading
                  OpCapability FragmentBarycentricKHR
                  OpExtension "SPV_KHR_fragment_shader_barycentric"
                  OpMemoryModel Logical GLSL450
                  OpEntryPoint Fragment %main "main" %bary %o
                  OpExecutionMode %main OriginUpperLeft
                  OpDecorate %bary BuiltIn BaryCoordKHR
                  OpDecorate %o Location 0
          %void = OpTypeVoid
             %3 = OpTypeFunction %void
         %float = OpTypeFloat 32
       %v3float = OpTypeVector %float 3
   %_ptr_Input_v3float = OpTypePointer Input %v3float
          %bary = OpVariable %_ptr_Input_v3float Input
   %_ptr_Output_v3float = OpTypePointer Output %v3float
             %o = OpVariable %_ptr_Output_v3float Output
          %main = OpFunction %void None %3
             %5 = OpLabel
             %6 = OpLoad %v3float %bary
                  OpStore %o %6
                  OpReturn
                  OpFunctionEnd
    */
   static const uint32_t words[] = {
      0x07230203, 0x00010500, 0x00070000, 0x0000000c, 0x00000000, 0x00020011,
      0x00000001, 0x00020011, 0x00000023, 0x00020011, 0x000014a4, 0x000a000a,
      0x5f565053, 0x5f52484b, 0x67617266, 0x746e656d, 0x6168735f, 0x5f726564,
      0x79726162, 0x746e6563, 0x00636972, 0x0003000e, 0x00000000, 0x00000001,
      0x0007000f, 0x00000004, 0x00000001, 0x6e69616d, 0x00000000, 0x00000002,
      0x00000003, 0x00030010, 0x00000001, 0x00000007, 0x00040047, 0x00000002,
      0x0000000b, 0x000014a6, 0x00040047, 0x00000003, 0x0000001e, 0x00000000,
      0x00020013, 0x00000004, 0x00030021, 0x00000005, 0x00000004, 0x00030016,
      0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000003,
      0x00040020, 0x00000008, 0x00000001, 0x00000007, 0x0004003b, 0x00000008,
      0x00000002, 0x00000001, 0x00040020, 0x00000009, 0x00000003, 0x00000007,
      0x0004003b, 0x00000009, 0x00000003, 0x00000003, 0x00050036, 0x00000004,
      0x00000001, 0x00000000, 0x00000005, 0x000200f8, 0x0000000a, 0x0004003d,
      0x00000007, 0x0000000b, 0x00000002, 0x0003003e, 0x00000003, 0x0000000b,
      0x000100fd, 0x00010038,
   };

   get_nir(sizeof(words) / sizeof(words[0]), words, MESA_SHADER_FRAGMENT);
   ASSERT_NE(shader, nullptr);
   EXPECT_FALSE(shader->info.fs.uses_sample_shading);
}
