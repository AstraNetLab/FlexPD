from fastapi import FastAPI, Request as FastAPIRequest
from fastapi.responses import JSONResponse

from store.controller import PoolManager, PoolType
from store.controller import NetworkManager
from scheduler.controller.global_scheduler import GlobalScheduler


async def update_decode_pool_status(request: FastAPIRequest):
    """
    接收 Decode 池的定期上报。
    使用 Request 对象解析数据。

    发送方请求格式:
    POST /decode_pool/update
    Content-Type: application/json

    {
        "pool_id": 1,
        "current_load": 5
    }
    """
    # 1. 解析与校验数据
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"detail": "Invalid JSON format"})

    pool_id = body.get("pool_id")
    current_load = body.get("current_load")

    if pool_id is None or current_load is None:
        return JSONResponse(
            status_code=422,
            content={"detail": "Missing required fields: 'pool_id' or 'current_load'"}
        )

    try:
        pool_id = int(pool_id)
        current_load = float(current_load)
    except ValueError:
        return JSONResponse(
            status_code=422,
            content={"detail": "Data type error: 'pool_id' must be int, 'current_load' must be float/int"}
        )

    # 2. 进行资源更新
    pool_mgr = PoolManager()
    success = pool_mgr.update_Pool_status(
        Pool_type=PoolType.DECODE,
        pool_id=pool_id,
        load=current_load
    )

    # 3. 处理结果
    if not success:
        # 修正：使用 content 参数
        return JSONResponse(
            status_code=404,
            content={"detail": f"Decode Pool {pool_id} not registered. Please call /register first."}
        )

    # 成功返回
    return {
        "status": "success"
    }


async def register_decode_pool(request: FastAPIRequest):
    """
    接收 Decode 池的注册请求，由调度器分配唯一 ool_id 并返回。

    发送方请求格式:
    POST /decode_pool/register
    Content-Type: application/json

    {
        "proxy_ip_address": "192.168.1.10",
        "proxy_port": 9090,
        "mem_bandwidth": 800.0,
        "GPU_type": "A100-80G"
    }

    返回格式:
    {
        "status": "success",
        "pool_id": 101,  <-- 服务端分配的ID
        "message": "..."
    }
    """
    # 1. 解析与校验数据
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"detail": "Invalid JSON format"})

    # 获取字段
    proxy_ip = body.get("proxy_ip_address")
    proxy_port = body.get("proxy_port")
    mem_bandwidth = body.get("mem_bandwidth")
    gpu_type = body.get("GPU_type", "")

    # 自动获取 IP (如果客户端未传)
    if proxy_ip is None and request.client:
        proxy_ip = request.client.host

    # 必填项检查
    if any(item is None for item in [proxy_ip, proxy_port, mem_bandwidth]):
        return JSONResponse(
            status_code=422,
            content={"detail": "Missing required fields: 'proxy_ip_address', 'proxy_port' or 'mem_bandwidth'"}
        )

    # 类型转换
    try:
        proxy_port = int(proxy_port)
        mem_bandwidth = float(mem_bandwidth)
        proxy_ip = str(proxy_ip)
    except ValueError:
        return JSONResponse(
            status_code=422,
            content={"detail": "Data type error: port must be int, bandwidth must be float"}
        )

    # 2. 生成 ID 并注册
    pool_mgr = PoolManager()

    # ID 分配逻辑
    new_pool_id = 0
    with pool_mgr.db_lock:
        # 获取当前所有 Decode 节点的 ID 列表
        current_ids = pool_mgr._pools[PoolType.DECODE.value].keys()
        if current_ids:
            # 简单的自增策略：最大ID + 1
            new_pool_id = max(current_ids) + 1
        else:
            # 如果是第一个节点，从 201 开始 (假设 Decode 从 200 段开始，也可以从 1 开始)
            new_pool_id = 201

            # 在锁内进行注册，防止并发下的 ID 冲突
        success = pool_mgr.register_Pool(
            Pool_type=PoolType.DECODE,
            pool_id=new_pool_id,
            ip=proxy_ip,
            port=proxy_port,
            capacity=mem_bandwidth
        )

        # 补充 GPU_type 信息
        if success:
            try:
                # 获取刚刚注册的对象 (因为在锁内，肯定存在)
                pool_obj = pool_mgr._pools[PoolType.DECODE.value].get(new_pool_id)
                if pool_obj:
                    pool_obj.GPU_type = str(gpu_type)
            except Exception:
                pass

    if not success:
        return JSONResponse(
            status_code=500,
            content={"detail": "Registration failed due to internal error."}
        )

    # 3. 返回分配的 ID
    return {
        "status": "success",
        "pool_id": new_pool_id,  # 返回给客户端，客户端后续心跳需带上此 ID
        "message": f"Registered successfully. Assigned ID: {new_pool_id}"
    }


async def update_prefill_pool_status(request: FastAPIRequest):
    """
    接收 Prefill 节点的定期上报。
    使用 Request 对象解析数据。

    发送方请求格式:
    POST /prefill_pool/update
    Content-Type: application/json

    {
        "pool_id": 1,
        "current_load": 5
    }
    """
    # 1. 解析与校验数据
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"detail": "Invalid JSON format"})

    pool_id = body.get("pool_id")
    current_load = body.get("current_load")

    if pool_id is None or current_load is None:
        return JSONResponse(
            status_code=422,
            content={"detail": "Missing required fields: 'pool_id' or 'current_load'"}
        )

    try:
        pool_id = int(pool_id)
        current_load = float(current_load)
    except ValueError:
        return JSONResponse(
            status_code=422,
            content={"detail": "Data type error: 'pool_id' must be int, 'current_load' must be float/int"}
        )

    # 2. 进行资源更新
    pool_mgr = PoolManager()

    # 获取 PrefillPool 实例以获取 max_prompt_throughput
    pool = pool_mgr.get_pool_by_id(PoolType.PREFILL, pool_id)
    if not pool:
        return JSONResponse(
            status_code=404,
            content={"detail": f"Prefill Pool {pool_id} not registered. Please call /register first."}
        )

    # 根据 max_prompt_throughput 归一化负载
    max_prompt_throughput = pool.max_prompt_throughput
    if max_prompt_throughput > 0:
        normalized_load = current_load / max_prompt_throughput
    else:
        normalized_load = 0.0

    success = pool_mgr.update_Pool_status(
        Pool_type=PoolType.PREFILL,
        pool_id=pool_id,
        load=normalized_load
    )

    # 3. 处理结果
    if not success:
        return JSONResponse(
            status_code=404,
            content={"detail": f"Prefill Pool {pool_id} not registered. Please call /register first."}
        )

    # 成功返回
    return {
        "status": "success"
    }


async def register_prefill_pool(request: FastAPIRequest):
    """
    接收 Prefill 节点的注册请求，由调度器分配唯一 pool_id 并返回。

    发送方请求格式:
    POST /prefill_pool/register
    Content-Type: application/json

    {
        "proxy_ip_address": "172.18.0.166",
        "proxy_port": 9090,
        "flops": 209.0,
        "GPU_type": "A100-80G"
    }

    返回格式:
    {
        "status": "success",
        "pool_id": 101,  <-- 服务端分配的ID
        "message": "..."
    }
    """
    # 1. 解析与校验数据 (不包含 pool_id)
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"detail": "Invalid JSON format"})

    # 获取字段 (无需获取 pool_id)
    proxy_ip = body.get("proxy_ip_address")
    proxy_port = body.get("proxy_port")
    flops = body.get("flops")
    gpu_type = body.get("GPU_type", "")
    max_prompt_throughput = body.get("max_prompt_throughput", 0.0)

    # 自动获取 IP (如果客户端未传)
    if proxy_ip is None and request.client:
        proxy_ip = request.client.host

    # 必填项检查
    if any(item is None for item in [proxy_ip, proxy_port, flops]):
        return JSONResponse(
            status_code=422,
            content={"detail": "Missing required fields: 'proxy_ip_address', 'proxy_port' or 'flops'"}
        )

    # 类型转换
    try:
        proxy_port = int(proxy_port)
        flops = float(flops)
        proxy_ip = str(proxy_ip)
    except ValueError:
        return JSONResponse(
            status_code=422,
            content={"detail": "Data type error: port must be int, flops must be float"}
        )

    # 2. 生成 ID 并注册
    pool_mgr = PoolManager()

    # ID 分配逻辑
    new_pool_id = 0
    with pool_mgr.db_lock:
        # 获取当前所有 Decode 节点的 ID 列表
        current_ids = pool_mgr._pools[PoolType.DECODE.value].keys()
        if current_ids:
            # 简单的自增策略：最大ID + 1
            new_pool_id = max(current_ids) + 1
        else:
            # 如果是第一个节点，从 1 开始
            new_pool_id = 1

            # 在锁内进行注册，防止并发下的 ID 冲突
        success = pool_mgr.register_Pool(
            Pool_type=PoolType.PREFILL,
            pool_id=new_pool_id,
            ip=proxy_ip,
            port=proxy_port,
            capacity=flops,
            max_prompt_throughput=max_prompt_throughput,
        )

        # 补充 GPU_type 信息
        if success:
            try:
                # 获取刚刚注册的对象 (因为在锁内，肯定存在)
                pool_obj = pool_mgr._pools[PoolType.PREFILL.value].get(new_pool_id)
                if pool_obj:
                    pool_obj.GPU_type = str(gpu_type)
            except Exception:
                pass

    if not success:
        return JSONResponse(
            status_code=500,
            content={"detail": "Registration failed due to internal error."}
        )

    # 3. 返回分配的 ID
    return {
        "status": "success",
        "pool_id": new_pool_id,  # 返回给客户端，客户端后续心跳需带上此 ID
        "message": f"Registered successfully. Assigned ID: {new_pool_id}"
    }


async def register_network_link(request: FastAPIRequest):
    """
    注册网络链路。
    输入两端节点的 IP 地址，调度器自动解析为 ID 并建立连接。

    发送方请求格式:
    POST /network/register
    {
        "prefill_ip": "192.168.1.10",
        "prefill_port": 9090,
        "decode_ip": "192.168.1.20",
        "decode_port": 9091,
        "bandwidth": 1000.0,
        "rtt": 10.5
    }
    """
    # 1. 解析与校验数据
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"detail": "Invalid JSON format"})

    p_ip = body.get("prefill_ip")
    p_port = body.get("prefill_port")
    d_ip = body.get("decode_ip")
    d_port = body.get("decode_port")
    bw = body.get("bandwidth")
    rtt = body.get("rtt")

    # 必填项检查
    if any(item is None for item in [p_ip, p_port, d_ip, d_port, bw, rtt]):
        return JSONResponse(
            status_code=422,
            content={
                "detail": "Missing required fields: 'prefill_ip', 'prefill_port', 'decode_ip', 'decode_port', 'bandwidth', or 'rtt'"}
        )

    # 类型转换与检查
    try:
        p_ip = str(p_ip).strip()
        d_ip = str(d_ip).strip()
        bw = float(bw)
        rtt = float(rtt)
    except ValueError:
        return JSONResponse(
            status_code=422,
            content={"detail": "Data type error: bandwidth/rtt must be float"}
        )

    # 2. IP -> ID 转换
    pool_mgr = PoolManager()
    # 查找 Prefill ID
    p_id = pool_mgr.get_id_by_ip_port(PoolType.PREFILL, p_ip, p_port)
    if p_id is None:
        return JSONResponse(
            status_code=404,
            content={
                "detail": f"Prefill Node with IP {p_ip} and Port {p_port} not found. Please register the node first."}
        )

    # 查找 Decode ID
    d_id = pool_mgr.get_id_by_ip_port(PoolType.DECODE, d_ip, d_port)
    if d_id is None:
        return JSONResponse(
            status_code=404,
            content={
                "detail": f"Decode Node with IP {d_ip} and Port {d_port} not found. Please register the node first."}
        )

    # 3. 调用管理器进行注册
    net_mgr = NetworkManager()

    success = net_mgr.update_network_status(
        prefill_id=p_id,
        decode_id=d_id,
        bandwidth=bw,
        rtt=rtt
    )

    # 4. 处理结果
    if not success:
        return JSONResponse(
            status_code=500,
            content={"detail": f"Internal error creating link P[{p_id}]->D[{d_id}]."}
        )

    return {
        "status": "success",
        "message": f"Network link {p_ip}(ID:{p_id}) -> {d_ip}(ID:{d_id}) registered."
    }


async def update_network_status(request: FastAPIRequest):
    """
    更新网络链路状态。
    输入 IP 地址，自动映射 ID 并更新。

    发送方请求格式:
    POST /network/update
    {
        "prefill_ip": "192.168.1.10",
        "prefill_port": 9090,
        "decode_ip": "192.168.1.20",
        "decode_port": 9091,
        "bandwidth": 850.0,
        "rtt": 12.0
    }
    """
    # 1. 解析与校验数据
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"detail": "Invalid JSON format"})

    p_ip = body.get("prefill_ip")
    p_port = body.get("prefill_port")
    d_ip = body.get("decode_ip")
    d_port = body.get("decode_port")
    bw = body.get("bandwidth")
    rtt = body.get("rtt")

    if any(item is None for item in [p_ip, p_port, d_ip, d_port, bw, rtt]):
        return JSONResponse(
            status_code=422,
            content={
                "detail": "Missing required fields: 'prefill_ip', 'prefill_port', 'decode_ip', 'decode_port', 'bandwidth', or 'rtt'"}
        )

    try:
        p_ip = str(p_ip).strip()
        d_ip = str(d_ip).strip()
        bw = float(bw)
        rtt = float(rtt)
    except ValueError:
        return JSONResponse(
            status_code=422,
            content={"detail": "Data type error."}
        )

    # 2. IP -> ID 转换
    pool_mgr = PoolManager()

    p_id = pool_mgr.get_id_by_ip_port(PoolType.PREFILL, p_ip, p_port)
    d_id = pool_mgr.get_id_by_ip_port(PoolType.DECODE, d_ip, d_port)

    if p_id is None or d_id is None:
        return JSONResponse(
            status_code=404,
            content={"detail": f"One of the nodes ({p_ip} or {d_ip}) is not registered."}
        )

    # 3. 调用管理器进行更新
    net_mgr = NetworkManager()

    success = net_mgr.update_network_status(
        prefill_id=p_id,
        decode_id=d_id,
        bandwidth=bw,
        rtt=rtt
    )

    # 4. 处理结果
    if not success:
        return JSONResponse(
            status_code=500,
            content={"detail": "Link update failed."}
        )

    return {
        "status": "success",
        "updated_link": f"P[{p_ip}]->D[{d_ip}]"
    }
