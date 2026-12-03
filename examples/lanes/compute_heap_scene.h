// Lanes self-test for a translated descriptor-indexed console BVH walk.
void compute_heap_scene(ID3D12Device* device) {
    Builder builder(device);
    Queue direct(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    auto* list = direct.list.Get();
    auto gpu = [&](UINT64 bytes, D3D12_RESOURCE_STATES state) {
        return buffer(device, D3D12_HEAP_TYPE_DEFAULT, bytes, state, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    };
    Memory inputs(65536);
    const float triangle[]{0, 0, 0, 1, 0, 0, 0, 1, 0};
    std::memcpy(inputs.base, triangle, sizeof(triangle));
    D3D12_RAYTRACING_GEOMETRY_DESC geometry{};
    geometry.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
    geometry.Triangles.VertexBuffer = {inputs.address(), 12};
    geometry.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
    geometry.Triangles.VertexCount = 3;
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bottom{}, top{};
    bottom.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    bottom.Inputs.NumDescs = 1;
    bottom.Inputs.pGeometryDescs = &geometry;
    top.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    top.Inputs.NumDescs = 1;
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO bs{}, ts{};
    builder.entry<Builder::Prebuild>(7)(builder.object, &bottom.Inputs, nullptr, &bs);
    builder.entry<Builder::Prebuild>(7)(builder.object, &top.Inputs, nullptr, &ts);
    auto scratch = gpu(std::max(bs.ScratchDataSizeInBytes, ts.ScratchDataSizeInBytes), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto blas = gpu(bs.ResultDataMaxSizeInBytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
    bottom.ScratchAccelerationStructureData = top.ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();
    bottom.DestAccelerationStructureData = blas->GetGPUVirtualAddress();
    builder.entry<Builder::Build>(3)(builder.object, list, &bottom, 0, nullptr);
    unordered_barrier(list);

    D3D12_DESCRIPTOR_HEAP_DESC heap_desc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 128, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    ComPtr<ID3D12DescriptorHeap> heap;
    check(device->CreateDescriptorHeap(&heap_desc, IID_PPV_ARGS(&heap)), "create scene descriptor heap");
    const SIZE_T cpu = method<frame_abi::CpuHandle>(heap.Get(), 9)(heap.Get());
    const UINT stride = device->GetDescriptorHandleIncrementSize(heap_desc.Type);
    auto handle = [&](UINT slot) { return D3D12_CPU_DESCRIPTOR_HANDLE{cpu + slot * SIZE_T(stride)}; };
    ComPtr<ID3D12Resource> scenes[2];
    for (UINT i = 0; i < 2; ++i) {
        D3D12_RAYTRACING_INSTANCE_DESC instance{};
        instance.Transform[0][0] = instance.Transform[1][1] = instance.Transform[2][2] = 1.f;
        instance.Transform[0][3] = i ? 16.f : 4.f;
        instance.InstanceMask = 255;
        instance.AccelerationStructure = blas->GetGPUVirtualAddress();
        const UINT offset = 256 + i * sizeof(instance);
        std::memcpy(inputs.base + offset, &instance, sizeof(instance));
        scenes[i] = gpu(ts.ResultDataMaxSizeInBytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
        top.Inputs.InstanceDescs = inputs.address(offset);
        top.DestAccelerationStructureData = scenes[i]->GetGPUVirtualAddress();
        builder.entry<Builder::Build>(3)(builder.object, list, &top, 0, nullptr);
        unordered_barrier(list);
        D3D12_SHADER_RESOURCE_VIEW_DESC view{};
        view.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
        view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        view.RaytracingAccelerationStructure.Location = top.DestAccelerationStructureData;
        device->CreateShaderResourceView(nullptr, &view, handle(100 + i));
    }

    D3D12_VERSIONED_ROOT_SIGNATURE_DESC signature{};
    signature.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    signature.Desc_1_1.Flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
    ComPtr<ID3DBlob> serialized;
    check(D3D12SerializeVersionedRootSignature(&signature, &serialized, nullptr), "serialize indexed scene root");
    ComPtr<ID3D12RootSignature> root;
    check(device->CreateRootSignature(0, serialized->GetBufferPointer(), serialized->GetBufferSize(), IID_PPV_ARGS(&root)),
          "create indexed scene root");
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = root.Get();
    desc.CS = {compute_heap_scene_shader, sizeof(compute_heap_scene_shader)};
    ComPtr<ID3D12PipelineState> pipeline;
    check(method<CreateComputePipeline>(device, device_create_compute)(device, &desc, 0, nullptr, IID_PPV_ARGS(&pipeline)),
          "create indexed scene pipeline");

    struct alignas(void*) ComputeStream {
        UINT root_tag = 0, pad_root = 0;
        ID3D12RootSignature* root;
        UINT shader_tag = 6, pad_shader = 0;
        D3D12_SHADER_BYTECODE shader;
    } stream{};
    stream.root = root.Get();
    stream.shader = desc.CS;
    D3D12_PIPELINE_STATE_STREAM_DESC stream_desc{sizeof(stream), &stream};
    ComPtr<ID3D12PipelineState> stream_pipeline;
    check(method<CreateStreamPipeline>(device, device_create_stream)(device, &stream_desc, IID_PPV_ARGS(&stream_pipeline)),
          "create indexed scene stream pipeline");

    const UINT slots[]{101, 100, 99, 127, 126, 100};
    constexpr UINT cases = UINT(std::size(slots)), words = 64 * 2, bytes = words * 4;
    auto selectors = buffer(device, D3D12_HEAP_TYPE_UPLOAD, sizeof(slots), D3D12_RESOURCE_STATE_GENERIC_READ);
    compute_fixture::upload(selectors.Get(), slots, sizeof(slots));
    auto selector = gpu(4, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.Format = DXGI_FORMAT_R32_TYPELESS;
    srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.Buffer = {0, 1, 0, D3D12_BUFFER_SRV_FLAG_RAW};
    device->CreateShaderResourceView(selector.Get(), &srv, handle(3));
    auto output = gpu(bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
    uav.Format = DXGI_FORMAT_R32_TYPELESS;
    uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    uav.Buffer = {0, words, 0, 0, D3D12_BUFFER_UAV_FLAG_RAW};
    device->CreateUnorderedAccessView(output.Get(), nullptr, &uav, handle(110));
    auto readback = buffer(device, D3D12_HEAP_TYPE_READBACK, cases * bytes, D3D12_RESOURCE_STATE_COPY_DEST);
    ID3D12DescriptorHeap* heaps[]{heap.Get()};
    method<BindHeaps>(list, slot_bind_heaps)(list, 1, heaps);
    method<SetRoot>(list, slot_compute_root)(list, root.Get());
    for (UINT i = 0; i < cases; ++i) {
        list->SetPipelineState(i % 2 ? stream_pipeline.Get() : pipeline.Get());
        list->CopyBufferRegion(selector.Get(), 0, selectors.Get(), i * 4, 4);
        compute_fixture::transition(list, selector.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        list->Dispatch(1, 1, 1);
        compute_fixture::transition(list, output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyBufferRegion(readback.Get(), i * bytes, output.Get(), 0, bytes);
        compute_fixture::transition(list, output.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        compute_fixture::transition(list, selector.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
    }
    direct.close();
    // The title can write a shader-visible slot after closing the list.
    D3D12_SHADER_RESOURCE_VIEW_DESC late{};
    late.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
    late.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    late.RaytracingAccelerationStructure.Location = scenes[0]->GetGPUVirtualAddress();
    device->CreateShaderResourceView(nullptr, &late, handle(126));
    ID3D12CommandList* batch[]{list};
    direct.queue->ExecuteCommandLists(1, batch);
    direct.signal();
    direct.finish("dispatch heap-selected scene walk");
    std::array<UINT, words * cases> got{};
    D3D12_RANGE read{0, sizeof(got)}, empty{};
    void* mapped{};
    check(readback->Map(0, &read, &mapped), "map indexed scene readback");
    std::memcpy(got.data(), mapped, sizeof(got));
    readback->Unmap(0, &empty);
    for (UINT i = 0; i < cases; ++i) {
        // Scene construction rounds transformed bounds outwards to enclose the triangle.
        const float minimum = (slots[i] == 100 || slots[i] == 126) ? std::nextafter(4.f, 0.f) :
                              slots[i] == 101 ? std::nextafter(16.f, 0.f) : 0.f;
        UINT bound;
        std::memcpy(&bound, &minimum, sizeof(bound));
        // The near scene's only instance is at block four, kind six. The far scene misses.
        const UINT child = (slots[i] == 100 || slots[i] == 126) ? (4u << 3 | 6u) : UINT_MAX;
        for (UINT lane = 0; lane < 64; ++lane) {
            const auto* pair = &got[i * words + 2 * lane];
            if (pair[0] == bound && pair[1] == child) continue;
            char message[180];
            std::snprintf(message, sizeof(message), "scene slot %u lane %u: expected %#x/%#x, got %#x/%#x",
                          slots[i], lane, bound, child, pair[0], pair[1]);
            throw std::runtime_error(message);
        }
    }
}
