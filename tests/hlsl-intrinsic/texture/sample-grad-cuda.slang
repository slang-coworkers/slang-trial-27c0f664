// `SampleGrad(s, location, gradX, gradY)` lowers to the CUDA `tex*Grad<T>` built-ins for
// every texture shape. The 3D and cube built-ins take float4 gradients, so their float3
// gradients are widened; array forms pass the layer as a separate int; a 3-component
// texel type fetches four components and reshapes back, as `SampleLevel` does.
//TEST:SIMPLE(filecheck=CUDA): -target cuda -entry computeMain -stage compute
//TEST:SIMPLE(filecheck=PTX): -target ptx -entry computeMain -stage compute

// A half texel has no `tex*Grad<T>` overload and is rejected at compile time, in both the
// separate-sampler and the combined form.
//DIAGNOSTIC_TEST:SIMPLE(diag=HALF): -target cuda -entry halfMain -stage compute
//DIAGNOSTIC_TEST:SIMPLE(diag=HALFC): -target cuda -entry halfCombinedMain -stage compute

Texture1D<float> t1D;
Texture2D<float> t2D;
Texture3D<float> t3D;
TextureCube<float> tCube;
Texture1DArray<float> t1DArray;
Texture2DArray<float> t2DArray;
TextureCubeArray<float> tCubeArray;

Texture2D<float3> t2DF3;
Texture3D<int3> t3DI3;
TextureCubeArray<uint3> tCubeArrayU3;
Texture2D<float4> t2DF4;

Sampler2D<float4> s2D;
SamplerCube<float> sCube;

Texture2D<half4> t2DHalf;
Sampler2D<half4> s2DHalf;

SamplerState samp;

RWStructuredBuffer<float> outF;
RWStructuredBuffer<float3> outF3;
RWStructuredBuffer<int3> outI3;
RWStructuredBuffer<uint3> outU3;
RWStructuredBuffer<float4> outF4;

// The half check is a per-specialization type predicate, so a generic texel type compiles.
T sampleGradGeneric<T : ITexelElement>(Texture2D<T> t, float2 uv, float2 ddx, float2 ddy)
{
    // CUDA: sampleGradGeneric
    // CUDA: tex2DGrad<float4{{ *}}>(
    return t.SampleGrad(samp, uv, ddx, ddy);
}

[numthreads(1, 1, 1)]
void computeMain(int3 tid: SV_DispatchThreadID)
{
    float g = float(tid.x) * 0.25;

    // CUDA: tex1DGrad<float>(
    outF[0] = t1D.SampleGrad(samp, 0.5, g, -g);

    // CUDA: tex2DGrad<float>(
    outF[1] = t2D.SampleGrad(samp, float2(0.5, 0.5), float2(g, 0.0), float2(0.0, g));

    // CUDA: tex3DGrad<float>({{.*}}_slang_vector_reshape<float, 4, float, 3>({{.*}}_slang_vector_reshape<float, 4, float, 3>(
    outF[2] = t3D.SampleGrad(samp, float3(0.5, 0.5, 0.5), float3(g, 0.0, 0.0), float3(0.0, g, 0.0));

    // CUDA: texCubemapGrad<float>({{.*}}_slang_vector_reshape<float, 4, float, 3>({{.*}}_slang_vector_reshape<float, 4, float, 3>(
    outF[3] = tCube.SampleGrad(samp, float3(1.0, 0.5, 0.5), float3(g, 0.0, 0.0), float3(0.0, g, 0.0));

    // CUDA: tex1DLayeredGrad<float>({{.*}}, int(
    outF[4] = t1DArray.SampleGrad(samp, float2(0.5, 1.0), g, -g);

    // CUDA: tex2DLayeredGrad<float>({{.*}}, int(
    outF[5] = t2DArray.SampleGrad(samp, float3(0.5, 0.5, 1.0), float2(g, 0.0), float2(0.0, g));

    // CUDA: texCubemapLayeredGrad<float>({{.*}}, int({{.*}}_slang_vector_reshape<float, 4, float, 3>({{.*}}_slang_vector_reshape<float, 4, float, 3>(
    outF[6] = tCubeArray.SampleGrad(samp, float4(1.0, 0.5, 0.5, 1.0), float3(g, 0.0, 0.0), float3(0.0, g, 0.0));

    // CUDA-NOT: tex2DGrad<float3
    // CUDA: _slang_vector_reshape<float, 3, float, 4>(tex2DGrad<float4>(
    outF3[0] = t2DF3.SampleGrad(samp, float2(0.5, 0.5), float2(g, 0.0), float2(0.0, g));

    // CUDA-NOT: tex3DGrad<int3
    // CUDA: _slang_vector_reshape<int, 3, int, 4>(tex3DGrad<int4>(
    outI3[0] = t3DI3.SampleGrad(samp, float3(0.5, 0.5, 0.5), float3(g, 0.0, 0.0), float3(0.0, g, 0.0));

    // CUDA-NOT: texCubemapLayeredGrad<uint3
    // CUDA: _slang_vector_reshape<uint, 3, uint, 4>(texCubemapLayeredGrad<uint4>(
    outU3[0] = tCubeArrayU3.SampleGrad(samp, float4(1.0, 0.5, 0.5, 1.0), float3(g, 0.0, 0.0), float3(0.0, g, 0.0));

    // CUDA: tex2DGrad<float4{{ *}}>(
    outF4[0] = t2DF4.SampleGrad(samp, float2(0.5, 0.5), float2(g, 0.0), float2(0.0, g));

    // Combined texture-samplers lower through the same CUDA built-ins.
    // CUDA: tex2DGrad<float4{{ *}}>(
    outF4[1] = s2D.SampleGrad(float2(0.5, 0.5), float2(g, 0.0), float2(0.0, g));

    // CUDA: texCubemapGrad<float>({{.*}}_slang_vector_reshape<float, 4, float, 3>({{.*}}_slang_vector_reshape<float, 4, float, 3>(
    outF[7] = sCube.SampleGrad(float3(1.0, 0.5, 0.5), float3(g, 0.0, 0.0), float3(0.0, g, 0.0));

    outF4[2] = sampleGradGeneric(t2DF4, float2(0.5, 0.5), float2(g, 0.0), float2(0.0, g));
}

// NVRTC accepts every call above.
// PTX: .entry computeMain
// PTX: tex.grad

[numthreads(1, 1, 1)]
void halfMain()
{
    outF4[0] = t2DHalf.SampleGrad(samp, float2(0.5, 0.5), float2(0.01, 0.0), float2(0.0, 0.01));
//HALF:                          ^ E41400
//HALF:                          ^ 'SampleGrad' of a half-typed texture is not supported for the 'cuda' target
}

[numthreads(1, 1, 1)]
void halfCombinedMain()
{
    outF4[0] = s2DHalf.SampleGrad(float2(0.5, 0.5), float2(0.01, 0.0), float2(0.0, 0.01));
//HALFC:                         ^ E41400
//HALFC:                         ^ 'SampleGrad' of a half-typed texture is not supported for the 'cuda' target
}
