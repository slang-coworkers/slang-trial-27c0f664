// `SampleGrad` passes its gradients through to the texture unit on CUDA, so they select
// the mip level. Each 4x4 chessboard texture has three mips: texel (0,0) of mip 0 is
// white (1.0) and the single texel of mip 2 is gray (0x80 / 255). Zero gradients sample
// mip 0; gradients of several texture widths clamp to mip 2. Vulkan runs the same checks.
//
// A cube gradient reaches the face coordinates only through the face projection, which
// keeps the LOD below 2 here even for very large gradients, and the backends filter cube
// mip 1 differently. A cube check therefore yields 1.0 when the sample lies between
// `SampleLevel` at LOD 1 and at LOD 2, that is, when the gradients set a LOD in (1, 2].
//
// The textures are combined texture-samplers because render-test binds a plain CUDA
// texture object with a maximum mip clamp of 0, so a separate `Texture*` reads mip 0 at
// every LOD on CUDA (`SampleLevel` included). Both `SampleGrad` forms share one CUDA
// lowering; sample-grad-cuda.slang checks the separate-sampler form's generated code.
//TEST(compute):COMPARE_COMPUTE_EX(filecheck-buffer=CHECK):-cuda -compute -shaderobj -output-using-type
//TEST(compute, vulkan):COMPARE_COMPUTE_EX(filecheck-buffer=CHECK):-vk -compute -shaderobj -output-using-type

//TEST_INPUT: TextureSampler1D(size=4, content = chessboard):name s1D
Sampler1D<float> s1D;
//TEST_INPUT: TextureSampler2D(size=4, content = chessboard):name s2D
Sampler2D<float> s2D;
//TEST_INPUT: TextureSampler3D(size=4, content = chessboard):name s3D
Sampler3D<float> s3D;
//TEST_INPUT: TextureSamplerCube(size=4, content = chessboard):name sCube
SamplerCube<float> sCube;
//TEST_INPUT: TextureSampler1D(size=4, content = chessboard, arrayLength=2):name s1DArray
Sampler1DArray<float> s1DArray;
//TEST_INPUT: TextureSampler2D(size=4, content = chessboard, arrayLength=2):name s2DArray
Sampler2DArray<float> s2DArray;
//TEST_INPUT: TextureSamplerCube(size=4, content = chessboard, arrayLength=2):name sCubeArray
SamplerCubeArray<float> sCubeArray;

//TEST_INPUT: ubuffer(data=[0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0], stride=4):out,name outputBuffer
RWStructuredBuffer<float> outputBuffer;

// The chessboard darkens monotonically from mip 1 to mip 2 at the sampled texel.
float isBetweenMip1AndMip2(float value, float mip1, float mip2)
{
    return (value < mip1 && value >= mip2) ? 1.0 : 0.0;
}

[numthreads(1, 1, 1)]
void computeMain()
{
    // Texel (0,0) of a 4x4 mip 0 is centered at 0.125. The cube direction
    // (1, 0.75, 0.75) hits the same texel of the +X face.
    float g = 8.0;
    float3 dir = float3(1.0, 0.75, 0.75);

    outputBuffer[0] = s1D.SampleGrad(0.125, 0.0, 0.0);
    outputBuffer[1] = s1D.SampleGrad(0.125, g, g);

    outputBuffer[2] = s2D.SampleGrad(float2(0.125, 0.125), float2(0.0), float2(0.0));
    outputBuffer[3] = s2D.SampleGrad(float2(0.125, 0.125), float2(g, 0.0), float2(0.0, g));

    outputBuffer[4] = s3D.SampleGrad(float3(0.125), float3(0.0), float3(0.0));
    outputBuffer[5] = s3D.SampleGrad(float3(0.125), float3(g, 0.0, 0.0), float3(0.0, g, 0.0));

    outputBuffer[6] = sCube.SampleGrad(dir, float3(0.0), float3(0.0));
    outputBuffer[7] = isBetweenMip1AndMip2(
        sCube.SampleGrad(dir, float3(0.0, 0.0, g), float3(0.0, g, 0.0)),
        sCube.SampleLevel(dir, 1.0),
        sCube.SampleLevel(dir, 2.0));

    outputBuffer[8] = s1DArray.SampleGrad(float2(0.125, 1.0), 0.0, 0.0);
    outputBuffer[9] = s1DArray.SampleGrad(float2(0.125, 1.0), g, g);

    outputBuffer[10] = s2DArray.SampleGrad(float3(0.125, 0.125, 1.0), float2(0.0), float2(0.0));
    outputBuffer[11] = s2DArray.SampleGrad(float3(0.125, 0.125, 1.0), float2(g, 0.0), float2(0.0, g));

    outputBuffer[12] = sCubeArray.SampleGrad(float4(dir, 1.0), float3(0.0), float3(0.0));
    outputBuffer[13] = isBetweenMip1AndMip2(
        sCubeArray.SampleGrad(float4(dir, 1.0), float3(0.0, 0.0, g), float3(0.0, g, 0.0)),
        sCubeArray.SampleLevel(float4(dir, 1.0), 1.0),
        sCubeArray.SampleLevel(float4(dir, 1.0), 2.0));

    // A single nonzero gradient still selects mip 2, so each of gradX and gradY reaches
    // its own built-in argument, and the z component survives the float4 widening.
    outputBuffer[14] = s2D.SampleGrad(float2(0.125, 0.125), float2(g, 0.0), float2(0.0));
    outputBuffer[15] = s2D.SampleGrad(float2(0.125, 0.125), float2(0.0), float2(0.0, g));
    outputBuffer[16] = s3D.SampleGrad(float3(0.125), float3(0.0, 0.0, g), float3(0.0));
    outputBuffer[17] = s3D.SampleGrad(float3(0.125), float3(0.0), float3(0.0, 0.0, g));
}

// CHECK: type: float
// CHECK-NEXT: 1.0
// CHECK-NEXT: 0.50196
// CHECK-NEXT: 1.0
// CHECK-NEXT: 0.50196
// CHECK-NEXT: 1.0
// CHECK-NEXT: 0.50196
// CHECK-NEXT: 1.0
// CHECK-NEXT: 1.0
// CHECK-NEXT: 1.0
// CHECK-NEXT: 0.50196
// CHECK-NEXT: 1.0
// CHECK-NEXT: 0.50196
// CHECK-NEXT: 1.0
// CHECK-NEXT: 1.0
// CHECK-NEXT: 0.50196
// CHECK-NEXT: 0.50196
// CHECK-NEXT: 0.50196
// CHECK-NEXT: 0.50196
