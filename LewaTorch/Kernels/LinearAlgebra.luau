--!native
--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Kernels.LinearAlgebra (matmul/dot)
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
local Registry = require(script.Parent.Registry)
local Enums = Types.Enums
type Kernel = Types.Kernel
type KernelContext = Types.KernelContext
local Access = require(script.Parent.Parent.Core.Storage.Access)
local DTypeDescriptor = require(script.Parent.Parent.Core.DType.Descriptor)
local Codec = require(script.Parent.Parent.Core.DType.Codec)
local StrideMod = require(script.Parent.Parent.Core.Tensor.Stride)
local Store = require(script.Parent.Store)
-- Task 603: both helpers now live in Store; the names are kept so the 16 call sites read unchanged.
-- Task 597: these were `local x = Store.f`, which captures the function at module load - so nothing can observe or replace
-- the fast-path seam afterwards, and a pin that counts Store calls sees zero and concludes the path did not run. Forwarding
-- instead costs one call per op (never per element) and makes the seam testable.
local function flatSeq(stor, base, total, bs, read, out)
    return Store.readRangeInto(stor, base, total, bs, read, out)
end
local function flattenF32(t, out)
    return Store.readFlatInto(t, out)
end
-- Logical-element helpers for the span-based kernels below. Results are
-- materialised into a flat Lua array and written back in one span sweep:
-- GetSpans allocates a table, so calling it per element (the old :get/:set_
-- loops) dominated mv/bmm/outer at every size above a few hundred elements.
-- Strided inputs are normalised once via :contiguous() rather than per element.
local function storeF32Slice(t: Types.Tensor, fromElem: number, count: number, src: {number}, es, writeFn, srcBase: number?)
	es = es or 4
	writeFn = writeFn or buffer.writef32
	if count <= 0 then return end
	local oi = (srcBase or fromElem) + 1
	for _, ssp in ipairs(t._storageHandle.storage:GetSpans(t.offset + fromElem * es, count * es)) do
		local buf, off = ssp.buffer, ssp.offset
		local cnt = ssp.length // es
		for _ = 1, cnt do
			writeFn(buf, off, src[oi])
			oi += 1
			off += es
		end
	end
end
-- Task 174du: contiguous f32 outputs larger than one 256 KB storage chunk are split
-- across many equal-size spans. Map a whole contiguous slice to its span buffers so
-- gemmAccum(NT) can write directly instead of building an M*N Lua table.
local function makeChunkMap(spans, totalElems, es)
    if #spans <= 1 then return nil end
    local firstLen = spans[1].length
    if firstLen <= 0 or firstLen % es ~= 0 then return nil end
    local chunk = firstLen // es
    local n = #spans
    local bufs = table.create(n) :: {buffer}
    local offs = table.create(n) :: {number}
    local sum = 0
    for i = 1, n do
        local ssp = spans[i]
        if ssp.length % es ~= 0 then return nil end
        local len = ssp.length // es
        if len <= 0 or (i < n and len ~= chunk) or (i == n and len > chunk) then return nil end
        sum += len
        bufs[i] = ssp.buffer
        offs[i] = ssp.offset
    end
    if sum ~= totalElems then return nil end
    return { bufs = bufs, offs = offs, chunk = chunk, es = es }
end
-- Bounded, reused scratch for one K-panel of B. A dense K*N Lua array costs
-- ~16 bytes per element, so a 5000x10000 weight meant allocating ~800 MB and
-- copying all 50M elements on every call - that copy, not the multiply, was
-- dominating batched linear. Panelling K bounds the scratch and keeps it hot
-- while every element of B is still read exactly once per call.
local SCRATCH_MAX = 1048576
-- Task 174ed: a fresh M*K A-flatten table is ~16 B/element and was the largest remaining
-- per-step Lua garbage in linear forward/backward. Cache one up to 1M elements per
-- coroutine (so a yield in a long GEMM cannot let another coroutine overwrite the panel
-- in use) and still let a huge one-off matmul's temporary table be collected.
local AFLAT_CACHE_MAX = 1048576
type ScratchEntry = { tab: {number}, cap: number }
type ScratchKey = thread | string
local scratchCache: { [ScratchKey]: ScratchEntry } = setmetatable({}, { __mode = "k" })
local aFlatCache: { [ScratchKey]: ScratchEntry } = setmetatable({}, { __mode = "k" })
local function cachedScratch(cache: { [ScratchKey]: ScratchEntry }, limit: number, n: number): {number}
    if n > limit then
        return table.create(n)
    end
    local key: ScratchKey = coroutine.running() or "main"
    local entry = cache[key]
    if entry == nil then
        entry = { tab = table.create(n), cap = n }
        cache[key] = entry
    elseif entry.cap < n then
        entry.tab = table.create(n)
        entry.cap = n
    end
    return entry.tab
end
local function scratchFor(n: number): {number}
    return cachedScratch(scratchCache, SCRATCH_MAX, n)
end
local function aFlatScratch(n: number): {number}
    return cachedScratch(aFlatCache, AFLAT_CACHE_MAX, n)
end
-- Task 120: span geometry for the GEMM fast path's A operand. Contiguous f32 A is read
-- straight from its storage spans in the K-loop, so no M*K Lua table is built.
type AGeom = { n: number, starts: {number}, ends: {number}, bufs: {buffer}, offs: {number} }
local function aGeomFromSpans(stor, offset: number, totalElems: number): AGeom
	local spans = stor:GetSpans(offset, totalElems * 4)
	local n = #spans
	local starts = table.create(n)
	local ends = table.create(n)
	local bufs = table.create(n)
	local offs = table.create(n)
	local acc = 0
	for i = 1, n do
		local sp = spans[i]
		assert(sp.length % 4 == 0, "gemm: misaligned A span")
		starts[i] = acc
		acc += sp.length // 4
		ends[i] = acc
		bufs[i] = sp.buffer
		offs[i] = sp.offset
	end
	assert(acc == totalElems, "gemm: short A spans")
	return { n = n, starts = starts, ends = ends, bufs = bufs, offs = offs }
end
local function aGeomFromFlat(flat: {number}, totalElems: number): AGeom
	local buf = buffer.create(totalElems * 4)
	for i = 1, totalElems do
		buffer.writef32(buf, (i - 1) * 4, flat[i])
	end
	return { n = 1, starts = { 0 }, ends = { totalElems }, bufs = { buf }, offs = { 0 } }
end
-- oFlat (M*N, row-major, zeroed) += A @ B for rows wholly inside [wrS, wrE).
-- aG is A's span geometry (task 120), row-major [M, K] read directly from storage spans;
-- B must be f32 and is normalised to contiguous once here rather than per element.
-- NT form: out[m, j] += sum_k A[m, k] * S[j, k] where B = S^T and S is a
-- contiguous [N, K] block. This is grad @ weight^T in every linear backward.
-- Materialising S^T into a contiguous [K, N] first costs a per-element
-- strided copy (measured 434 s for 50M elements); reading S row-wise here
-- costs one span read per row instead.
local function gemmAccumNT(aG: AGeom, b: Types.Tensor, K: number, N: number, oFlat: {number}?, wrS: number, wrE: number, oBuf: buffer?, oOff: number?, oBase: number?, es, readFn, writeFn, oChunks)
	local storage = b._storageHandle.storage
	-- Task 48: the column stride is not always K (a narrowed-then-transposed view
	-- has ld = its parent row length), so read it instead of assuming a packed
	-- transpose. This keeps such views on the no-copy NT path.
	local ld = b.strides[2]
	es = es or 4
	local readFB = readFn or buffer.readf32
	local writeFB = writeFn or buffer.writef32
	local wbuf = oBuf
	local off = oOff or 0
	local tbl = oFlat :: {number}
	local cbufs: {buffer}? = nil
	local coffs: {number}? = nil
	local cchunk = 0
	local ces = es
	if oChunks ~= nil then
		cbufs = oChunks.bufs
		coffs = oChunks.offs
		cchunk = oChunks.chunk
		ces = oChunks.es or es
	end
	local base0 = oBase or wrS
	local r1 = wrS // N
	local r2 = (wrE - 1) // N
	local readA = buffer.readf32
	local aStarts, aEnds, aBufs, aOffs, aNSp = aG.starts, aG.ends, aG.bufs, aG.offs, aG.n
	local rowSp = table.create(r2 + 2)
	local rowBuf: {buffer} = table.create(r2 + 2)
	local rowOff = table.create(r2 + 2)
	local rowRem = table.create(r2 + 2)
	local rb = rawget(_G, "__lewaTorchGemmChunkHeight")
	if rb ~= 1 and rb ~= 2 and rb ~= 4 then rb = 4 end
	local kbs = (rawget(_G, "__lewaTorchScratchMax") or SCRATCH_MAX) // 3
	if kbs > K then
		kbs = K
	end
	if kbs < 1 then
		kbs = 1
	end
	local need = kbs * 3
	local bvec = table.create(kbs) :: {vector}
	local vs = { vector.zero, vector.zero, vector.zero, vector.zero }
	local yieldT = os.clock()
	local kb = 0
	while kb < K do
		local klen = K - kb
		if klen > kbs then
			klen = kbs
		end
		for i = r1, r2 do
			local e = i * K + kb
			local lo, hi = 1, aNSp
			while lo < hi do
				local mid = (lo + hi + 1) // 2
				if aStarts[mid] <= e then lo = mid else hi = mid - 1 end
			end
			local idx = i + 1
			rowSp[idx] = lo
			rowBuf[idx] = aBufs[lo]
			rowOff[idx] = aOffs[lo] + (e - aStarts[lo]) * 4
			rowRem[idx] = aEnds[lo] - e
		end
		-- Task 174dj: when the packed column range fits the scratch budget, read the whole
		-- panel with one GetSpans call instead of one per 3-column group (and per group column).
		-- Narrowed/wide views (ld > K) and oversized panels keep the old per-group path below.
		local panelNeed = (N - 1) * ld + klen
		local usePanel = ld <= K and panelNeed <= SCRATCH_MAX
		local grow = need
		if usePanel and panelNeed > grow then
			grow = panelNeed
		end
		local scratch = scratchFor(grow)
		if usePanel then
			local q = 0
			for _, ssp in ipairs(storage:GetSpans(b.offset + kb * es, panelNeed * es)) do
				assert(ssp.length % es == 0, "gemmAccumNT: misaligned span")
				local buf, off = ssp.buffer, ssp.offset
				local cnt = ssp.length // es
				for _ = 1, cnt do
					q += 1
					scratch[q] = readFB(buf, off)
					off += es
				end
			end
			assert(q == panelNeed, "gemmAccumNT: short b panel")
		end
		local jj = 0
		while jj < N do
			local gsz = N - jj
			if gsz > 3 then
				gsz = 3
			end
			if usePanel and gsz == 3 then
				local b1 = jj * ld
				local b2 = b1 + ld
				local b3 = b2 + ld
				for pp = 1, klen do
					bvec[pp] = vector.create(scratch[b1 + pp], scratch[b2 + pp], scratch[b3 + pp])
				end
			else
				-- Tail group (N % 3 ~= 0) or a panel too wide to pack: keep the old per-group loop.
				for g = 1, 3 do
					local q = (g - 1) * kbs
					if g <= gsz then
						for _, ssp in ipairs(storage:GetSpans(b.offset + ((jj + g - 1) * ld + kb) * es, klen * es)) do
							assert(ssp.length % es == 0, "gemmAccumNT: misaligned span")
							local buf, off = ssp.buffer, ssp.offset
							local cnt = ssp.length // es
							for _ = 1, cnt do
								q += 1
								scratch[q] = readFB(buf, off)
								off += es
							end
						end
					else
						for _ = 1, klen do
							q += 1
							scratch[q] = 0
						end
					end
				end
				local i1, i2, i3 = 1, kbs + 1, 2 * kbs + 1
				for pp = 1, klen do
					bvec[pp] = vector.create(scratch[i1], scratch[i2], scratch[i3])
					i1 += 1
					i2 += 1
					i3 += 1
				end
			end
			local lim = klen - (klen % 4)
			local ii = r1
			while ii <= r2 do
				local remRows = r2 - ii + 1
				local n = if rb == 1 then 1 elseif rb == 2 then (if remRows >= 2 then 2 else 1) else (if remRows >= 4 then 4 else 1)
				if n == 4 then
					local x0, x1, x2, x3 = ii + 1, ii + 2, ii + 3, ii + 4
					local s0, s1, s2, s3 = rowSp[x0], rowSp[x1], rowSp[x2], rowSp[x3]
					local b0, b1, b2, b3 = rowBuf[x0], rowBuf[x1], rowBuf[x2], rowBuf[x3]
					local o0, o1, o2, o3 = rowOff[x0], rowOff[x1], rowOff[x2], rowOff[x3]
					local m0, m1, m2, m3 = rowRem[x0], rowRem[x1], rowRem[x2], rowRem[x3]
					local v0, v1, v2, v3 = vector.zero, vector.zero, vector.zero, vector.zero
					local pp = 1
					while pp <= klen do
						local seg = klen - pp + 1
						if m0 < seg then seg = m0 end
						if m1 < seg then seg = m1 end
						if m2 < seg then seg = m2 end
						if m3 < seg then seg = m3 end
						local segEnd = pp + seg - 1
						local vecEnd = segEnd
						if vecEnd > lim then vecEnd = lim end
						while pp + 3 <= vecEnd do
							local bb0, bb1, bb2, bb3 = bvec[pp], bvec[pp + 1], bvec[pp + 2], bvec[pp + 3]
							local a0 = readA(b0, o0)
							local a1 = readA(b0, o0 + 4)
							local a2 = readA(b0, o0 + 8)
							local a3 = readA(b0, o0 + 12)
							v0 += a0 * bb0
							v0 += a1 * bb1
							v0 += a2 * bb2
							v0 += a3 * bb3
							a0 = readA(b1, o1)
							a1 = readA(b1, o1 + 4)
							a2 = readA(b1, o1 + 8)
							a3 = readA(b1, o1 + 12)
							v1 += a0 * bb0
							v1 += a1 * bb1
							v1 += a2 * bb2
							v1 += a3 * bb3
							a0 = readA(b2, o2)
							a1 = readA(b2, o2 + 4)
							a2 = readA(b2, o2 + 8)
							a3 = readA(b2, o2 + 12)
							v2 += a0 * bb0
							v2 += a1 * bb1
							v2 += a2 * bb2
							v2 += a3 * bb3
							a0 = readA(b3, o3)
							a1 = readA(b3, o3 + 4)
							a2 = readA(b3, o3 + 8)
							a3 = readA(b3, o3 + 12)
							v3 += a0 * bb0
							v3 += a1 * bb1
							v3 += a2 * bb2
							v3 += a3 * bb3
							o0 += 16; o1 += 16; o2 += 16; o3 += 16
							pp += 4
						end
						while pp <= segEnd do
							local bv = bvec[pp]
							v0 += readA(b0, o0) * bv
							v1 += readA(b1, o1) * bv
							v2 += readA(b2, o2) * bv
							v3 += readA(b3, o3) * bv
							o0 += 4; o1 += 4; o2 += 4; o3 += 4
							pp += 1
						end
						m0 -= seg; m1 -= seg; m2 -= seg; m3 -= seg
						if pp <= klen then
							if m0 == 0 then s0 += 1; b0 = aBufs[s0]; o0 = aOffs[s0]; m0 = aEnds[s0] - aStarts[s0] end
							if m1 == 0 then s1 += 1; b1 = aBufs[s1]; o1 = aOffs[s1]; m1 = aEnds[s1] - aStarts[s1] end
							if m2 == 0 then s2 += 1; b2 = aBufs[s2]; o2 = aOffs[s2]; m2 = aEnds[s2] - aStarts[s2] end
							if m3 == 0 then s3 += 1; b3 = aBufs[s3]; o3 = aOffs[s3]; m3 = aEnds[s3] - aStarts[s3] end
						end
					end
					vs[1], vs[2], vs[3], vs[4] = v0, v1, v2, v3
				elseif n == 2 then
					local x0, x1 = ii + 1, ii + 2
					local s0, s1 = rowSp[x0], rowSp[x1]
					local b0, b1 = rowBuf[x0], rowBuf[x1]
					local o0, o1 = rowOff[x0], rowOff[x1]
					local m0, m1 = rowRem[x0], rowRem[x1]
					local v0, v1 = vector.zero, vector.zero
					local pp = 1
					while pp <= klen do
						local seg = klen - pp + 1
						if m0 < seg then seg = m0 end
						if m1 < seg then seg = m1 end
						local segEnd = pp + seg - 1
						local vecEnd = segEnd
						if vecEnd > lim then vecEnd = lim end
						while pp + 3 <= vecEnd do
							local bb0, bb1, bb2, bb3 = bvec[pp], bvec[pp + 1], bvec[pp + 2], bvec[pp + 3]
							v0 += readA(b0, o0) * bb0
							v0 += readA(b0, o0 + 4) * bb1
							v0 += readA(b0, o0 + 8) * bb2
							v0 += readA(b0, o0 + 12) * bb3
							v1 += readA(b1, o1) * bb0
							v1 += readA(b1, o1 + 4) * bb1
							v1 += readA(b1, o1 + 8) * bb2
							v1 += readA(b1, o1 + 12) * bb3
							o0 += 16; o1 += 16
							pp += 4
						end
						while pp <= segEnd do
							local bv = bvec[pp]
							v0 += readA(b0, o0) * bv
							v1 += readA(b1, o1) * bv
							o0 += 4; o1 += 4
							pp += 1
						end
						m0 -= seg; m1 -= seg
						if pp <= klen then
							if m0 == 0 then s0 += 1; b0 = aBufs[s0]; o0 = aOffs[s0]; m0 = aEnds[s0] - aStarts[s0] end
							if m1 == 0 then s1 += 1; b1 = aBufs[s1]; o1 = aOffs[s1]; m1 = aEnds[s1] - aStarts[s1] end
						end
					end
					vs[1], vs[2] = v0, v1
				else
					local x0 = ii + 1
					local s0 = rowSp[x0]
					local b0 = rowBuf[x0]
					local o0 = rowOff[x0]
					local m0 = rowRem[x0]
					local vsum: vector = vector.zero
					local pp = 1
					while pp <= klen do
						local seg = klen - pp + 1
						if m0 < seg then seg = m0 end
						local segEnd = pp + seg - 1
						local vecEnd = segEnd
						if vecEnd > lim then vecEnd = lim end
						while pp + 3 <= vecEnd do
							vsum += readA(b0, o0) * bvec[pp]
							vsum += readA(b0, o0 + 4) * bvec[pp + 1]
							vsum += readA(b0, o0 + 8) * bvec[pp + 2]
							vsum += readA(b0, o0 + 12) * bvec[pp + 3]
							o0 += 16
							pp += 4
						end
						while pp <= segEnd do
							vsum += readA(b0, o0) * bvec[pp]
							o0 += 4
							pp += 1
						end
						m0 -= seg
						if m0 == 0 and pp <= klen then
							s0 += 1
							b0 = aBufs[s0]
							o0 = aOffs[s0]
							m0 = aEnds[s0] - aStarts[s0]
						end
					end
					vs[1] = vsum
				end
				for r = 1, n do
					local vsum = vs[r]
					local oRow = (ii + r - 1) * N + jj
					if wbuf ~= nil then
						local w = wbuf :: buffer
						local ob = off + oRow * es
						if kb == 0 then
							writeFB(w, ob, vsum.x)
						else
							writeFB(w, ob, readFB(w, ob) + vsum.x)
						end
						if gsz >= 2 then
							if kb == 0 then
								writeFB(w, ob + es, vsum.y)
							else
								writeFB(w, ob + es, readFB(w, ob + es) + vsum.y)
							end
						end
						if gsz == 3 then
							if kb == 0 then
								writeFB(w, ob + es * 2, vsum.z)
							else
								writeFB(w, ob + es * 2, readFB(w, ob + es * 2) + vsum.z)
							end
						end
					elseif cbufs ~= nil then
						local rel = oRow - wrS
						local ci = rel // cchunk
						local idx = rel - ci * cchunk
						local cb = cbufs[ci + 1]
						local co = coffs[ci + 1] + idx * ces
						if idx + gsz <= cchunk then
							if kb == 0 then
								writeFB(cb, co, vsum.x)
								if gsz >= 2 then writeFB(cb, co + ces, vsum.y) end
								if gsz == 3 then writeFB(cb, co + 2 * ces, vsum.z) end
							else
								writeFB(cb, co, readFB(cb, co) + vsum.x)
								if gsz >= 2 then writeFB(cb, co + ces, readFB(cb, co + ces) + vsum.y) end
								if gsz == 3 then writeFB(cb, co + 2 * ces, readFB(cb, co + 2 * ces) + vsum.z) end
							end
						else
							for k = 1, gsz do
								local relk = rel + k - 1
								local cik = relk // cchunk
								local cbk = cbufs[cik + 1]
								local cok = coffs[cik + 1] + (relk - cik * cchunk) * ces
								local v = if k == 1 then vsum.x elseif k == 2 then vsum.y else vsum.z
								if kb == 0 then writeFB(cbk, cok, v) else writeFB(cbk, cok, readFB(cbk, cok) + v) end
							end
						end
					else
						tbl[oRow - base0 + 1] += vsum.x
						if gsz >= 2 then
							tbl[oRow - base0 + 2] += vsum.y
						end
						if gsz == 3 then
							tbl[oRow - base0 + 3] += vsum.z
						end
					end
				end
				ii += n
			end
			jj += 3
		end
		kb += klen
		if os.clock() - yieldT > 2 then
			yieldT = os.clock()
			if coroutine.isyieldable() then
				task.wait()
			end
		end
	end
end
local function gemmAccum(aG: AGeom, b: Types.Tensor, K: number, N: number, oFlat: {number}?, wrS: number, wrE: number, oBuf: buffer?, oOff: number?, oBase: number?, es, readFn, writeFn, oChunks)
	if b.strides[1] == 1 and b.strides[2] > 0 and K > 1 and N > 1 then
		gemmAccumNT(aG, b, K, N, oFlat, wrS, wrE, oBuf, oOff, oBase, es, readFn, writeFn, oChunks)
		do
			local cc = rawget(_G, "__lewaTorchGemmCopies")
			if type(cc) ~= "table" then
				cc = { direct = 0, copied = 0 }
				rawset(_G, "__lewaTorchGemmCopies", cc)
			end
			cc.direct += 1
		end
		return
	end
	local src = b
	if b.strides[1] ~= N or b.strides[2] ~= 1 then
		src = b:contiguous()
	do
		local cc = rawget(_G, "__lewaTorchGemmCopies")
		if type(cc) ~= "table" then
			cc = { direct = 0, copied = 0 }
			rawset(_G, "__lewaTorchGemmCopies", cc)
		end
		cc.copied += 1
	end
	end
	local bStorage = src._storageHandle.storage
	local readFB = buffer.readf32
	local writeFB = buffer.writef32
	local wbuf = oBuf
	local off = oOff or 0
	local tbl = oFlat :: {number}
	local cbufs: {buffer}? = nil
	local coffs: {number}? = nil
	local cchunk = 0
	local ces = es
	if oChunks ~= nil then
		cbufs = oChunks.bufs
		coffs = oChunks.offs
		cchunk = oChunks.chunk
		ces = oChunks.es or es
	end
	local base0 = oBase or wrS
	local r1 = wrS // N
	local r2 = (wrE - 1) // N
	local readA = buffer.readf32
	local aStarts, aEnds, aBufs, aOffs, aNSp = aG.starts, aG.ends, aG.bufs, aG.offs, aG.n
	local rowSp = table.create(r2 + 2)
	local rowBuf: {buffer} = table.create(r2 + 2)
	local rowOff = table.create(r2 + 2)
	local rowRem = table.create(r2 + 2)
	local rb = rawget(_G, "__lewaTorchGemmChunkHeight")
	if rb ~= 1 and rb ~= 2 and rb ~= 4 then rb = 4 end
	local kbs = (rawget(_G, "__lewaTorchScratchMax") or SCRATCH_MAX) // N
	if kbs < 1 then
		kbs = 1
	elseif kbs > K then
		kbs = K
	end
	local bvec = table.create(kbs) :: {vector}
	local vs = { vector.zero, vector.zero, vector.zero, vector.zero }
	-- Task 108/119: resolve B spans once for the whole packed B (bvec is hoisted above the panel
	-- loop too); task 119 reads the panel values straight from the span buffers while building
	-- bvec, so no per-panel scratch table copy is made.
	local bSpans = bStorage:GetSpans(src.offset, K * N * 4)
	local nSp = #bSpans
	local spStart = table.create(nSp)
	local spEnd = table.create(nSp)
	local spBufs = table.create(nSp)
	local spOffs = table.create(nSp)
	local accE = 0
	for i = 1, nSp do
		local ssp = bSpans[i]
		assert(ssp.length % 4 == 0, "gemmAccum: misaligned b span")
		spStart[i] = accE
		accE += ssp.length // 4
		spEnd[i] = accE
		spBufs[i] = ssp.buffer
		spOffs[i] = ssp.offset
	end
	assert(accE == K * N, "gemmAccum: short b spans")
	local function spIndexAt(e: number): number
		local lo, hi = 1, nSp
		while lo < hi do
			local mid = (lo + hi + 1) // 2
			if spStart[mid] <= e then lo = mid else hi = mid - 1 end
		end
		return lo
	end
	local yieldT = os.clock()
	local kb = 0
	while kb < K do
		local klen = K - kb
		if klen > kbs then
			klen = kbs
		end
		for i = r1, r2 do
			local e = i * K + kb
			local lo, hi = 1, aNSp
			while lo < hi do
				local mid = (lo + hi + 1) // 2
				if aStarts[mid] <= e then lo = mid else hi = mid - 1 end
			end
			local idx = i + 1
			rowSp[idx] = lo
			rowBuf[idx] = aBufs[lo]
			rowOff[idx] = aOffs[lo] + (e - aStarts[lo]) * 4
			rowRem[idx] = aEnds[lo] - e
		end
		local jj = 0
		while jj < N do
			local bsz = math.min(3, N - jj)
			local e1 = kb * N + jj
			local i1 = spIndexAt(e1)
			if bsz == 3 then
				local e2, e3 = e1 + 1, e1 + 2
				local i2, i3 = spIndexAt(e2), spIndexAt(e3)
				for pp = 1, klen do
					while e1 >= spEnd[i1] do i1 += 1 end
					while e2 >= spEnd[i2] do i2 += 1 end
					while e3 >= spEnd[i3] do i3 += 1 end
					bvec[pp] = vector.create(
						readFB(spBufs[i1], spOffs[i1] + (e1 - spStart[i1]) * 4),
						readFB(spBufs[i2], spOffs[i2] + (e2 - spStart[i2]) * 4),
						readFB(spBufs[i3], spOffs[i3] + (e3 - spStart[i3]) * 4))
					e1 += N; e2 += N; e3 += N
				end
			elseif bsz == 2 then
				local e2 = e1 + 1
				local i2 = spIndexAt(e2)
				for pp = 1, klen do
					while e1 >= spEnd[i1] do i1 += 1 end
					while e2 >= spEnd[i2] do i2 += 1 end
					bvec[pp] = vector.create(
						readFB(spBufs[i1], spOffs[i1] + (e1 - spStart[i1]) * 4),
						readFB(spBufs[i2], spOffs[i2] + (e2 - spStart[i2]) * 4), 0)
					e1 += N; e2 += N
				end
			else
				for pp = 1, klen do
					while e1 >= spEnd[i1] do i1 += 1 end
					bvec[pp] = vector.create(readFB(spBufs[i1], spOffs[i1] + (e1 - spStart[i1]) * 4), 0, 0)
					e1 += N
				end
			end
						local lim = klen - (klen % 4)
			local ii = r1
			while ii <= r2 do
				local remRows = r2 - ii + 1
				local n = if rb == 1 then 1 elseif rb == 2 then (if remRows >= 2 then 2 else 1) else (if remRows >= 4 then 4 else 1)
				if n == 4 then
					local x0, x1, x2, x3 = ii + 1, ii + 2, ii + 3, ii + 4
					local s0, s1, s2, s3 = rowSp[x0], rowSp[x1], rowSp[x2], rowSp[x3]
					local b0, b1, b2, b3 = rowBuf[x0], rowBuf[x1], rowBuf[x2], rowBuf[x3]
					local o0, o1, o2, o3 = rowOff[x0], rowOff[x1], rowOff[x2], rowOff[x3]
					local m0, m1, m2, m3 = rowRem[x0], rowRem[x1], rowRem[x2], rowRem[x3]
					local v0, v1, v2, v3 = vector.zero, vector.zero, vector.zero, vector.zero
					local pp = 0
					while pp < klen do
						local seg = klen - pp
						if m0 < seg then seg = m0 end
						if m1 < seg then seg = m1 end
						if m2 < seg then seg = m2 end
						if m3 < seg then seg = m3 end
						local segEnd = pp + seg
						local vecEnd = segEnd
						if vecEnd > lim then vecEnd = lim end
						while pp + 4 <= vecEnd do
							local bb0, bb1, bb2, bb3 = bvec[pp + 1], bvec[pp + 2], bvec[pp + 3], bvec[pp + 4]
							local a0 = readA(b0, o0)
							local a1 = readA(b0, o0 + 4)
							local a2 = readA(b0, o0 + 8)
							local a3 = readA(b0, o0 + 12)
							v0 += a0 * bb0
							v0 += a1 * bb1
							v0 += a2 * bb2
							v0 += a3 * bb3
							a0 = readA(b1, o1)
							a1 = readA(b1, o1 + 4)
							a2 = readA(b1, o1 + 8)
							a3 = readA(b1, o1 + 12)
							v1 += a0 * bb0
							v1 += a1 * bb1
							v1 += a2 * bb2
							v1 += a3 * bb3
							a0 = readA(b2, o2)
							a1 = readA(b2, o2 + 4)
							a2 = readA(b2, o2 + 8)
							a3 = readA(b2, o2 + 12)
							v2 += a0 * bb0
							v2 += a1 * bb1
							v2 += a2 * bb2
							v2 += a3 * bb3
							a0 = readA(b3, o3)
							a1 = readA(b3, o3 + 4)
							a2 = readA(b3, o3 + 8)
							a3 = readA(b3, o3 + 12)
							v3 += a0 * bb0
							v3 += a1 * bb1
							v3 += a2 * bb2
							v3 += a3 * bb3
							o0 += 16; o1 += 16; o2 += 16; o3 += 16
							pp += 4
						end
						while pp < segEnd do
							local bv = bvec[pp + 1]
							v0 += readA(b0, o0) * bv
							v1 += readA(b1, o1) * bv
							v2 += readA(b2, o2) * bv
							v3 += readA(b3, o3) * bv
							o0 += 4; o1 += 4; o2 += 4; o3 += 4
							pp += 1
						end
						m0 -= seg; m1 -= seg; m2 -= seg; m3 -= seg
						if pp < klen then
							if m0 == 0 then s0 += 1; b0 = aBufs[s0]; o0 = aOffs[s0]; m0 = aEnds[s0] - aStarts[s0] end
							if m1 == 0 then s1 += 1; b1 = aBufs[s1]; o1 = aOffs[s1]; m1 = aEnds[s1] - aStarts[s1] end
							if m2 == 0 then s2 += 1; b2 = aBufs[s2]; o2 = aOffs[s2]; m2 = aEnds[s2] - aStarts[s2] end
							if m3 == 0 then s3 += 1; b3 = aBufs[s3]; o3 = aOffs[s3]; m3 = aEnds[s3] - aStarts[s3] end
						end
					end
					vs[1], vs[2], vs[3], vs[4] = v0, v1, v2, v3
				elseif n == 2 then
					local x0, x1 = ii + 1, ii + 2
					local s0, s1 = rowSp[x0], rowSp[x1]
					local b0, b1 = rowBuf[x0], rowBuf[x1]
					local o0, o1 = rowOff[x0], rowOff[x1]
					local m0, m1 = rowRem[x0], rowRem[x1]
					local v0, v1 = vector.zero, vector.zero
					local pp = 0
					while pp < klen do
						local seg = klen - pp
						if m0 < seg then seg = m0 end
						if m1 < seg then seg = m1 end
						local segEnd = pp + seg
						local vecEnd = segEnd
						if vecEnd > lim then vecEnd = lim end
						while pp + 4 <= vecEnd do
							local bb0, bb1, bb2, bb3 = bvec[pp + 1], bvec[pp + 2], bvec[pp + 3], bvec[pp + 4]
							v0 += readA(b0, o0) * bb0
							v0 += readA(b0, o0 + 4) * bb1
							v0 += readA(b0, o0 + 8) * bb2
							v0 += readA(b0, o0 + 12) * bb3
							v1 += readA(b1, o1) * bb0
							v1 += readA(b1, o1 + 4) * bb1
							v1 += readA(b1, o1 + 8) * bb2
							v1 += readA(b1, o1 + 12) * bb3
							o0 += 16; o1 += 16
							pp += 4
						end
						while pp < segEnd do
							local bv = bvec[pp + 1]
							v0 += readA(b0, o0) * bv
							v1 += readA(b1, o1) * bv
							o0 += 4; o1 += 4
							pp += 1
						end
						m0 -= seg; m1 -= seg
						if pp < klen then
							if m0 == 0 then s0 += 1; b0 = aBufs[s0]; o0 = aOffs[s0]; m0 = aEnds[s0] - aStarts[s0] end
							if m1 == 0 then s1 += 1; b1 = aBufs[s1]; o1 = aOffs[s1]; m1 = aEnds[s1] - aStarts[s1] end
						end
					end
					vs[1], vs[2] = v0, v1
				else
					local x0 = ii + 1
					local s0 = rowSp[x0]
					local b0 = rowBuf[x0]
					local o0 = rowOff[x0]
					local m0 = rowRem[x0]
					local vsum: vector = vector.zero
					local pp = 0
					while pp < klen do
						local seg = klen - pp
						if m0 < seg then seg = m0 end
						local segEnd = pp + seg
						local vecEnd = segEnd
						if vecEnd > lim then vecEnd = lim end
						while pp + 4 <= vecEnd do
							vsum += readA(b0, o0) * bvec[pp + 1]
							vsum += readA(b0, o0 + 4) * bvec[pp + 2]
							vsum += readA(b0, o0 + 8) * bvec[pp + 3]
							vsum += readA(b0, o0 + 12) * bvec[pp + 4]
							o0 += 16
							pp += 4
						end
						while pp < segEnd do
							vsum += readA(b0, o0) * bvec[pp + 1]
							o0 += 4
							pp += 1
						end
						m0 -= seg
						if m0 == 0 and pp < klen then
							s0 += 1
							b0 = aBufs[s0]
							o0 = aOffs[s0]
							m0 = aEnds[s0] - aStarts[s0]
						end
					end
					vs[1] = vsum
				end
				for r = 1, n do
					local vsum = vs[r]
					local oRow = (ii + r - 1) * N + jj
					if wbuf ~= nil then
						local w = wbuf :: buffer
						local ob = off + oRow * 4
						if kb == 0 then
							writeFB(w, ob, vsum.x)
						else
							writeFB(w, ob, readFB(w, ob) + vsum.x)
						end
						if bsz >= 2 then
							if kb == 0 then
								writeFB(w, ob + 4, vsum.y)
							else
								writeFB(w, ob + 4, readFB(w, ob + 4) + vsum.y)
							end
						end
						if bsz == 3 then
							if kb == 0 then
								writeFB(w, ob + 8, vsum.z)
							else
								writeFB(w, ob + 8, readFB(w, ob + 8) + vsum.z)
							end
						end
					elseif cbufs ~= nil then
						local rel = oRow - wrS
						local ci = rel // cchunk
						local idx = rel - ci * cchunk
						local cb = cbufs[ci + 1]
						local co = coffs[ci + 1] + idx * ces
						if idx + bsz <= cchunk then
							if kb == 0 then
								writeFB(cb, co, vsum.x)
								if bsz >= 2 then writeFB(cb, co + ces, vsum.y) end
								if bsz == 3 then writeFB(cb, co + 2 * ces, vsum.z) end
							else
								writeFB(cb, co, readFB(cb, co) + vsum.x)
								if bsz >= 2 then writeFB(cb, co + ces, readFB(cb, co + ces) + vsum.y) end
								if bsz == 3 then writeFB(cb, co + 2 * ces, readFB(cb, co + 2 * ces) + vsum.z) end
							end
						else
							for k = 1, bsz do
								local relk = rel + k - 1
								local cik = relk // cchunk
								local cbk = cbufs[cik + 1]
								local cok = coffs[cik + 1] + (relk - cik * cchunk) * ces
								local v = if k == 1 then vsum.x elseif k == 2 then vsum.y else vsum.z
								if kb == 0 then writeFB(cbk, cok, v) else writeFB(cbk, cok, readFB(cbk, cok) + v) end
							end
						end
					else
						tbl[oRow - base0 + 1] += vsum.x
						if bsz >= 2 then
							tbl[oRow - base0 + 2] += vsum.y
						end
						if bsz == 3 then
							tbl[oRow - base0 + 3] += vsum.z
						end
					end
				end
				ii += n
			end
			if os.clock() - yieldT > 2 then
				yieldT = os.clock()
				if coroutine.isyieldable() then
					task.wait()
				end
			end
			jj += bsz
		end
		kb += klen
	end
end
local OperationMod = require(script.Parent.Parent.Execution.Operation)
local mmKernel: Kernel = {
	name="matmul",
	kind=Enums.KernelKind.Generic,
	signature={operation="matmul", dtype=nil, device=Enums.Device.CPU, inputCount=2, outputCount=1, kind=Enums.KernelKind.Generic},
	canExecute=function() return true end,
	execute=function(_, ctx: KernelContext)
		local a = ctx.inputs[1] :: Types.Tensor
		local b = ctx.inputs[2] :: Types.Tensor
		-- Unconditional: a pre-allocated output must never skip validation
		-- (silent garbage otherwise). Router validates first; this is
		-- defense in depth for direct kernel callers.
		assert(a.ndim == 2 and b.ndim == 2, "matmul kernel needs 2D inputs")
		-- Task 174bp: mixed dtypes would be read at a.dtype's size and written at a.dtype; refuse.
		if a.dtype ~= b.dtype then
			error("matmul: mixed dtypes " .. tostring(a.dtype) .. " and " .. tostring(b.dtype)
				.. " are not supported; cast one tensor first", 2)
		end
		assert(a.shape[2] == b.shape[1], "matmul: inner mismatch [" .. table.concat(a.shape, "x") .. "] @ [" .. table.concat(b.shape, "x") .. "]")
		local out = ctx.outputs[1] :: Types.Tensor
		if not out then
			out = Tensor.new({a.shape[1], b.shape[2]}, {dtype=a.dtype})
			ctx.outputs[1]=out
		end
		local MM0 = a.shape[1]
		local KK0 = a.shape[2]
		local NN0 = b.shape[2]
		if MM0 == 0 or NN0 == 0 or KK0 == 0 then
		if MM0 * NN0 > 0 then out:fill_(0) end
		return
		end
		local M = a.shape[1]
		local K = a.shape[2]
		local N = b.shape[2]
		local dtype = a.dtype
		local bs = DTypeDescriptor.ByteSize(dtype)
		-- Task 174gv: wide-integer codecs decode to word tables ({ lo, hi } for 64-bit,
		-- { w0..w3 } for 128-bit), so the flat-array arithmetic below cannot run on them.
		-- Use the same element-wise Tensor:get/set_ path as dot/mv/bmm, which folds the
		-- words into one Lua number (exact up to 2^53; larger 128-bit values raise in the
		-- scalar read) and writes through the wide codec. The loop honours workRange.
		if dtype == Enums.DType.Int64 or dtype == Enums.DType.UInt64
			or dtype == Enums.DType.Int128 or dtype == Enums.DType.UInt128 then
			local s, e = 0, M * N
			if ctx.workRange then s = ctx.workRange[1] e = ctx.workRange[2] end
			if e <= s then return end
			local r1, r2 = s // N, (e - 1) // N
			for i = r1, r2 do
				local j0 = math.max(1, s - i * N + 1)
				local j1 = math.min(N, e - i * N)
				for j = j0, j1 do
					local acc = 0
					for k = 1, K do
						acc += a:get({ i + 1, k }) * b:get({ k, j })
					end
					out:set_({ i + 1, j }, acc)
				end
			end
			return
		end
-- pre-flatten both inputs to Lua arrays for cache-friendly access
		-- this avoids all index validation, metatable dispatch, and span lookup
		-- on every inner-loop element
		local aStorage = a._storageHandle.storage
		local bStorage = b._storageHandle.storage
		local oStorage = out._storageHandle.storage
		local aStride1 = a.strides[1]
		local aStride2 = a.strides[2]
		local bStride1 = b.strides[1]
		local bStride2 = b.strides[2]
		local readFA = if dtype == Enums.DType.Float32 then buffer.readf32 else Codec.Get(dtype).Read
		local writeFA = if dtype == Enums.DType.Float32 then buffer.writef32 else Codec.Get(dtype).Write
		local aC = StrideMod.IsContiguous(a.shape, a.strides)
		-- Fast path: accumulate straight from B storage in K-panels, so no
		-- K*N Lua array is ever materialised.
		local f32All = dtype == Enums.DType.Float32 and b.dtype == Enums.DType.Float32 and out.dtype == Enums.DType.Float32
		-- Task 653: do not widen this to Float64. The element size and codec are
		-- threaded through gemmAccum(NT) and storeF32Slice now, but the accumulator
		-- is `vsum: vector`, and Luau vectors are f32 lanes: an f64 tensor routed
		-- here measured 1.005e-08 against a double reference (0.00e+00 on the
		-- generic path). Widening the gate would sell seconds for digits.
		-- Task 747: measurement seam. "loop" forces the generic path, so the two paths can be
		-- timed on the same operands; "gemm" asserts the fast path and fails loudly when the
		-- shape cannot take it. Unset, the gate below is exactly what it was.
		local forcePath = rawget(_G, "__lewaTorchForcePath")
		local wrS, wrE = 0, M * N
		if ctx.workRange then wrS = ctx.workRange[1] wrE = ctx.workRange[2] end
		-- gemmAccum visits whole rows only; a non-row-aligned range must use the generic tail.
		local fast = f32All and StrideMod.IsContiguous(out.shape, out.strides) and forcePath ~= "loop" and wrS % N == 0 and wrE % N == 0
		if forcePath == "gemm" and not fast then
			error("__lewaTorchForcePath=gemm: this shape cannot take the gemm path (f32 contiguous only)", 0)
		end
		-- Task 120: contiguous f32 A is read straight from its storage spans in the K-loop,
		-- so no M*K flat Lua array is built on the common fast path. aFlat is kept only for
		-- strided A (and the generic path below).
		local aFlat: {number}? = nil
		local aGeom: AGeom? = nil
		if fast and dtype == Enums.DType.Float32 and aC then
			aGeom = aGeomFromSpans(aStorage, a.offset, M * K)
		else
		local aFlatT = aFlatScratch(M * K)
		aFlat = aFlatT
		-- Task 579: the A view may have negative strides (as_strided). Resolve spans over
		-- the true byte min/max range; positive-stride views keep the old range exactly.
		local aMin, aMax = a.offset, a.offset
		local aSpan1 = (M - 1) * aStride1 * bs
		local aSpan2 = (K - 1) * aStride2 * bs
		if aSpan1 < 0 then aMin += aSpan1 else aMax += aSpan1 end
		if aSpan2 < 0 then aMin += aSpan2 else aMax += aSpan2 end
		local aSp = aStorage:GetSpans(aMin, aMax - aMin + bs)
		local aSi = 1
		local aBuf, aSo, aEo, aOo = aSp[1].buffer, aMin, aMin + aSp[1].length, aSp[1].offset
		local aDone = false
		if aC then flatSeq(aStorage, a.offset, M * K, bs, readFA, aFlatT) aDone = true end
		if not aDone then
		if aStride1 == 1 and aStride2 > 0 then
			-- Task 174dc: a transposed-A view (attention backward `128x16:1,128`) has columns
			-- contiguous in storage. Read each K-column as spans instead of checking spans for
			-- every element; write into the row-major flat A at [i*K + k + 1].
			local colBytes = M * bs
			local colStrideBytes = aStride2 * bs
			if readFA == buffer.readf32 then
				for k = 0, K - 1 do
					local spans = aStorage:GetSpans(a.offset + k * colStrideBytes, colBytes)
					local row = 0
					for _, ssp in ipairs(spans) do
						local buf, off, rem = ssp.buffer, ssp.offset, ssp.length
						local cnt = rem // 4
						for _ = 1, cnt do
							aFlatT[row * K + k + 1] = buffer.readf32(buf, off)
							row += 1
							off += 4
						end
					end
				end
			else
				for k = 0, K - 1 do
					local spans = aStorage:GetSpans(a.offset + k * colStrideBytes, colBytes)
					local row = 0
					for _, ssp in ipairs(spans) do
						local buf, off, rem = ssp.buffer, ssp.offset, ssp.length
						local cnt = rem // bs
						for _ = 1, cnt do
							aFlatT[row * K + k + 1] = readFA(buf, off)
							row += 1
							off += bs
						end
					end
				end
			end
		else
		for i = 0, M - 1 do
			for k = 0, K - 1 do
				local byteOff = a.offset + (i * aStride1 + k * aStride2) * bs
				if byteOff < aSo or byteOff >= aEo then
					aSi = 1
					local s0 = aSp[1]
					aBuf, aSo, aEo, aOo = s0.buffer, aMin, aMin + s0.length, s0.offset
					while byteOff >= aEo do
					aSi += 1
					local ssp = aSp[aSi]
					aBuf = ssp.buffer
					aSo = aEo
					aEo = aEo + ssp.length
					aOo = ssp.offset
					end
				end
				aFlatT[i * K + k + 1] = readFA(aBuf, aOo + (byteOff - aSo))
			end
		end
		end
		end
		if fast then
			aGeom = aGeomFromFlat(aFlatT, M * K)
		end
		end
		if fast then
			if wrE <= wrS then
			
				return
			
			end
			-- Task 73: write the accumulator straight into the output f32 storage when
			-- the whole slice is one contiguous span; a 50 M gradient would otherwise
			-- cost a ~800 MB Lua table plus a full copy pass.
			local oSpans = oStorage:GetSpans(out.offset + wrS * bs, (wrE - wrS) * bs)
			local oBuf: buffer?, oOff: number = nil, 0
			if #oSpans == 1 and oSpans[1].length == (wrE - wrS) * bs then
				oBuf = oSpans[1].buffer
				oOff = oSpans[1].offset - wrS * bs
			end
			-- Task 174du: contiguous f32 outputs larger than one storage chunk use the
			-- chunk map and write straight into each span buffer; no M*N Lua table.
			local oChunks = nil
			if oBuf == nil and rawget(_G, "__lewaTorchGemmChunkSlow") ~= true
				and wrS % N == 0 and wrE % N == 0 then
				oChunks = makeChunkMap(oSpans, wrE - wrS, bs)
			end
			local oFlat: {number}? = if oBuf == nil and oChunks == nil then table.create(wrE - wrS, 0) else nil
			local stats = rawget(_G, "__lewaTorchGemmStats")
			if type(stats) ~= "table" then
				stats = { directRows = 0, tableRows = 0, genericRows = 0, chunkRows = 0 }
				rawset(_G, "__lewaTorchGemmStats", stats)
			end
			if oBuf ~= nil then
				stats.directRows += 1
			elseif oChunks ~= nil then
				stats.directRows += 1
				stats.chunkRows = (stats.chunkRows or 0) + 1
			else
				stats.tableRows += 1
			end
			gemmAccum(aGeom :: AGeom, b, K, N, oFlat, wrS, wrE, oBuf, oOff, wrS, bs, readFA, writeFA, oChunks)
			if oFlat ~= nil then
				storeF32Slice(out, wrS, wrE - wrS, oFlat, bs, writeFA, 0)
			end
			return
		end
		-- Generic path: needs B in a flat array for the column-wise inner loop
		local aFlatArr = aFlat :: {number}
		local bFlat = table.create(K * N)
		flattenF32(b, bFlat)
		-- Task 174dw: f64 contiguous outputs across equal-size spans use a banded
		-- chunk writer; rows per band = __lewaTorchGemmChunkHeight (1/2/4), with a fixed
		-- 4-row scratch so heap stays equal across heights.
		if dtype == Enums.DType.Float64 and StrideMod.IsContiguous(out.shape, out.strides)
			and rawget(_G, "__lewaTorchGemmChunkSlow") ~= true and ctx.workRange == nil then
			local oSpans = oStorage:GetSpans(out.offset, M * N * bs)
			local oChunks = makeChunkMap(oSpans, M * N, bs)
			if oChunks ~= nil then
				local rb = rawget(_G, "__lewaTorchGemmChunkHeight")
				if rb ~= 1 and rb ~= 2 and rb ~= 4 then rb = 4 end
				local band = table.create(4 * N, 0)
				local bufs, offs, cchunk, ces = oChunks.bufs, oChunks.offs, oChunks.chunk, oChunks.es
				local writeF = writeFA
				local outPos = 0
				local i = 0
				while i < M do
					local h = rb
					if i + h > M then h = M - i end
					local count = h * N
					for q = 1, count do band[q] = 0 end
					for r = 0, h - 1 do
						local aRow = (i + r) * K
						local oRow = r * N
						for k = 0, K - 1 do
							local av = aFlatArr[aRow + k + 1]
							if av ~= 0 then
								local bRow = k * N
								for j = 0, N - 1 do
									band[oRow + j + 1] += av * bFlat[bRow + j + 1]
								end
							end
						end
					end
					local left = count
					local bi = 1
					while left > 0 do
						local ci = outPos // cchunk
						local idx = outPos - ci * cchunk
						local take = cchunk - idx
						if take > left then take = left end
						local buf = bufs[ci + 1]
						local off = offs[ci + 1] + idx * ces
						for q = 1, take do
							writeF(buf, off, band[bi])
							bi += 1
							off += ces
						end
						outPos += take
						left -= take
					end
					i += h
				end
				local stats = rawget(_G, "__lewaTorchGemmStats")
				if type(stats) ~= "table" then
					stats = { directRows = 0, tableRows = 0, genericRows = 0, chunkRows = 0 }
					rawset(_G, "__lewaTorchGemmStats", stats)
				end
				stats.directRows += 1
				stats.chunkRows = (stats.chunkRows or 0) + 1
				return
			end
		end
		local s, e = 0, M * N
		if ctx.workRange then s = ctx.workRange[1] e = ctx.workRange[2] end
		if e <= s then return end
		local stats = rawget(_G, "__lewaTorchGemmStats")
		if type(stats) ~= "table" then
			stats = { directRows = 0, tableRows = 0, genericRows = 0, chunkRows = 0 }
			rawset(_G, "__lewaTorchGemmStats", stats)
		end
		stats.genericRows = (stats.genericRows or 0) + 1
		local r1, r2 = s // N, (e - 1) // N
		local oFlat = table.create((r2 - r1 + 1) * N, 0)
		for i = r1, r2 do
			local aRow = i * K
			local oRow = (i - r1) * N
			for k = 0, K - 1 do
				local av = aFlatArr[aRow + k + 1]
				if av ~= 0 then
					local bRow = k * N
					for j = 0, N - 1 do
						oFlat[oRow + j + 1] += av * bFlat[bRow + j + 1]
					end
				end
			end
		end
		local outStride1 = out.strides[1]
		local outStride2 = out.strides[2]
		for li = s, e - 1 do
			local i = li // N
			local j = li % N
			local byteOff = out.offset + (i * outStride1 + j * outStride2) * bs
			local spans = oStorage:GetSpans(byteOff, bs)
			Codec.Write(dtype, spans[1].buffer, spans[1].offset, oFlat[(i - r1) * N + j + 1])
		end
	end,
}
Registry.Register(mmKernel)
local outerKernel: Kernel = {
    name="outer",
    kind=Enums.KernelKind.Generic,
    signature={operation="outer", dtype=nil, device=Enums.Device.CPU, inputCount=2, outputCount=1, kind=Enums.KernelKind.Generic},
    canExecute=function() return true end,
    execute=function(_, ctx: KernelContext)
        local a = ctx.inputs[1] :: Types.Tensor
        local b = ctx.inputs[2] :: Types.Tensor
        assert(a.ndim == 1 and b.ndim == 1, "outer expects 1D vectors")
        local n, m = a.shape[1], b.shape[1]
        local out = ctx.outputs[1] :: Types.Tensor
        if not out then
            out = Tensor.new({n, m}, {dtype=a.dtype})
            ctx.outputs[1] = out
        end
        if a.dtype ~= b.dtype then
            error("outer: mixed dtypes " .. tostring(a.dtype) .. " and " .. tostring(b.dtype)
                .. " are not supported; cast one tensor first", 2)
        end
        local wrS, wrE = 0, n * m
        if ctx.workRange then wrS = ctx.workRange[1] wrE = ctx.workRange[2] end
        if wrE <= wrS then return end
        local fast = a.dtype == Enums.DType.Float32 and b.dtype == Enums.DType.Float32 and out.dtype == Enums.DType.Float32 and StrideMod.IsContiguous(out.shape, out.strides)
        if fast then
            local aFlat = table.create(n)
            local bFlat = table.create(m)
            flattenF32(a, aFlat)
            flattenF32(b, bFlat)
            local oFlat = table.create(n * m)
            for i = 0, n - 1 do
                local av = aFlat[i + 1]
                local row = i * m
                for j = 0, m - 1 do
                    oFlat[row + j + 1] = av * bFlat[j + 1]
                end
            end
            storeF32Slice(out, wrS, wrE - wrS, oFlat)
            return
        end
        for li = wrS, wrE - 1 do
            local i = li // m + 1
            local j = li % m + 1
            out:set_({i, j}, a:get({i}) * b:get({j}))
        end
    end,
}
Registry.Register(outerKernel)
local mvKernel: Kernel = {
    name="mv",
    kind=Enums.KernelKind.Generic,
    signature={operation="mv", dtype=nil, device=Enums.Device.CPU, inputCount=2, outputCount=1, kind=Enums.KernelKind.Generic},
    canExecute=function() return true end,
    execute=function(_, ctx: KernelContext)
        local a = ctx.inputs[1] :: Types.Tensor
        local v = ctx.inputs[2] :: Types.Tensor
        assert(a.ndim == 2 and v.ndim == 1 and a.shape[2] == v.shape[1], "mv shape")
        local n, k = a.shape[1], a.shape[2]
        local out = ctx.outputs[1] :: Types.Tensor
        if not out then
            out = Tensor.new({n}, {dtype=a.dtype})
            ctx.outputs[1] = out
        end
        if a.dtype ~= v.dtype then
            error("mv: mixed dtypes " .. tostring(a.dtype) .. " and " .. tostring(v.dtype)
                .. " are not supported; cast one tensor first", 2)
        end
        local s, e = 0, n
        if ctx.workRange then s = ctx.workRange[1] e = ctx.workRange[2] end
        if e <= s then return end
        local fast = a.dtype == Enums.DType.Float32 and v.dtype == Enums.DType.Float32 and out.dtype == Enums.DType.Float32 and StrideMod.IsContiguous(out.shape, out.strides)
        if fast then
            local aFlat = table.create(n * k)
            local vFlat = table.create(k)
            flattenF32(a, aFlat)
            flattenF32(v, vFlat)
            local oFlat = table.create(n)
            local lim = k - (k % 4)
            for i = s, e - 1 do
                local row = i * k
                local acc = 0
                local pp = 0
                while pp < lim do
                    local p1 = row + pp + 1
                    acc += aFlat[p1] * vFlat[pp + 1] + aFlat[p1 + 1] * vFlat[pp + 2] + aFlat[p1 + 2] * vFlat[pp + 3] + aFlat[p1 + 3] * vFlat[pp + 4]
                    pp += 4
                end
                while pp < k do
                    acc += aFlat[row + pp + 1] * vFlat[pp + 1]
                    pp += 1
                end
                oFlat[i + 1] = acc
            end
            storeF32Slice(out, s, e - s, oFlat)
            return
        end
        for i = s, e - 1 do
            local acc = 0
            for kk = 1, k do acc += a:get({i + 1, kk}) * v:get({kk}) end
            out:set_({i + 1}, acc)
        end
    end,
}
Registry.Register(mvKernel)
local bmmKernel: Kernel = {
    name="bmm",
    kind=Enums.KernelKind.Generic,
    signature={operation="bmm", dtype=nil, device=Enums.Device.CPU, inputCount=2, outputCount=1, kind=Enums.KernelKind.Generic},
    canExecute=function() return true end,
    execute=function(_, ctx: KernelContext)
        local a = ctx.inputs[1] :: Types.Tensor
        local b = ctx.inputs[2] :: Types.Tensor
        assert(a.ndim == 3 and b.ndim == 3 and a.shape[1] == b.shape[1] and a.shape[3] == b.shape[2], "bmm shape")
        local B, N, M, P = a.shape[1], a.shape[2], a.shape[3], b.shape[3]
        local out = ctx.outputs[1] :: Types.Tensor
        if not out then
            out = Tensor.new({B, N, P}, {dtype=a.dtype})
            ctx.outputs[1] = out
        end
        if a.dtype ~= b.dtype then
            error("bmm: mixed dtypes " .. tostring(a.dtype) .. " and " .. tostring(b.dtype)
                .. " are not supported; cast one tensor first", 2)
        end
        local total = B * N * P
        local s, e = 0, total
        if ctx.workRange then s = ctx.workRange[1] e = ctx.workRange[2] end
        if e <= s then return end
        local fast = a.dtype == Enums.DType.Float32 and b.dtype == Enums.DType.Float32 and out.dtype == Enums.DType.Float32 and StrideMod.IsContiguous(out.shape, out.strides)
        if fast then
            local aFlat = table.create(B * N * M)
            local bFlat = table.create(B * M * P)
            flattenF32(a, aFlat)
            flattenF32(b, bFlat)
            local oFlat = table.create(total)
            local lim = M - (M % 4)
            for bi = 0, B - 1 do
                local aBase = bi * N * M
                local bBase = bi * M * P
                local oBase = bi * N * P
                for i = 0, N - 1 do
                    local aRow = aBase + i * M
                    local oRow = oBase + i * P
                    for j = 0, P - 1 do
                        local acc = 0
                        local pp = 0
                        while pp < lim do
                            local bp = bBase + pp * P + j + 1
                            acc += aFlat[aRow + pp + 1] * bFlat[bp] + aFlat[aRow + pp + 2] * bFlat[bp + P] + aFlat[aRow + pp + 3] * bFlat[bp + 2 * P] + aFlat[aRow + pp + 4] * bFlat[bp + 3 * P]
                            pp += 4
                        end
                        while pp < M do
                            acc += aFlat[aRow + pp + 1] * bFlat[bBase + pp * P + j + 1]
                            pp += 1
                        end
                        oFlat[oRow + j + 1] = acc
                    end
                end
            end
            storeF32Slice(out, s, e - s, oFlat)
            return
        end
        for li = s, e - 1 do
            local tmp = li
            local pw = (tmp % P) + 1
            tmp = tmp // P
            local nw = (tmp % N) + 1
            local bi = (tmp // N) + 1
            local acc = 0
            for kk = 1, M do acc += a:get({bi, nw, kk}) * b:get({bi, kk, pw}) end
            out:set_({bi, nw, pw}, acc)
        end
    end,
}
Registry.Register(bmmKernel)
local addmmKernel: Kernel = {
    name="addmm",
    kind=Enums.KernelKind.Generic,
    signature={operation="addmm", dtype=nil, device=Enums.Device.CPU, inputCount=3, outputCount=1, kind=Enums.KernelKind.Generic},
    canExecute=function() return true end,
    execute=function(_, ctx: KernelContext)
        local selfT = ctx.inputs[1] :: Types.Tensor
        local m1 = ctx.inputs[2] :: Types.Tensor
        local m2 = ctx.inputs[3] :: Types.Tensor
        -- Defense in depth: the Router validates too, but a direct kernel caller
        -- must never get silent garbage from a mis-shaped call.
        assert(selfT.ndim == 2 and m1.ndim == 2 and m2.ndim == 2, "addmm kernel needs 2D inputs")
        assert(m1.shape[2] == m2.shape[1], "addmm kernel inner mismatch")
        assert(selfT.shape[1] == m1.shape[1] and selfT.shape[2] == m2.shape[2], "addmm kernel self mismatch")
        -- Task 174bq: addmm wrote selfT.dtype over both matrix operands; refuse mixed dtypes like matmul.
        if selfT.dtype ~= m1.dtype or selfT.dtype ~= m2.dtype then
            error("addmm: mixed dtypes " .. tostring(selfT.dtype) .. ", " .. tostring(m1.dtype)
                .. " and " .. tostring(m2.dtype) .. " are not supported; cast one tensor first", 2)
        end
        local ex: Types.ExecutionContext = ctx.execution
        local alpha = ex.alpha or 1
        local beta = ex.beta or 1
        local M, N, K = selfT.shape[1], selfT.shape[2], m1.shape[2]
        local out = ctx.outputs[1] :: Types.Tensor
        if not out then
            out = Tensor.new({M, N}, {dtype=selfT.dtype})
            ctx.outputs[1] = out
        end
        local total = M * N
        local f32 = Enums.DType.Float32
        local nonNeg = selfT.strides[1] >= 0 and selfT.strides[2] >= 0 and m1.strides[1] >= 0 and m1.strides[2] >= 0 and m2.strides[1] >= 0 and m2.strides[2] >= 0
        -- Task 747: same seam as mmKernel, so addmm's pair can be timed on one shape.
        local forcePathAdd = rawget(_G, "__lewaTorchForcePath")
        if forcePathAdd == "loop" then
            -- fall through to the generic tail below
        end
        if total > 0 and M * K > 0 and K * N > 0 and nonNeg and selfT.dtype == f32 and m1.dtype == f32 and m2.dtype == f32 and out.dtype == f32 and StrideMod.IsContiguous(out.shape, out.strides) and forcePathAdd ~= "loop" and (ctx.workRange == nil or (ctx.workRange[1] % N == 0 and ctx.workRange[2] % N == 0)) then
            -- Heavy path: A@B accumulates out of B storage in K-panels (no K*N
            -- Lua array), then alpha/beta are applied once over the M*N result.
            local readF = buffer.readf32
            local aGeom: AGeom
            if m1.dtype == f32 and StrideMod.IsContiguous(m1.shape, m1.strides) then
                aGeom = aGeomFromSpans(m1._storageHandle.storage, m1.offset, M * K)
            else
                local aFlat = aFlatScratch(M * K)
                flattenF32(m1, aFlat)
                aGeom = aGeomFromFlat(aFlat, M * K)
            end
            local wrS, wrE = 0, total
            if ctx.workRange then
                wrS = ctx.workRange[1]
                wrE = ctx.workRange[2]
            end
            if wrE <= wrS then return end
                        -- Task 81: keep the accumulator in the output's own f32 storage when the
            -- written slice is one contiguous span; the oFlat table costs ~16 B/element
            -- (~800 MB for a 50 M gradient) plus a full copy pass.
            local outStore = out._storageHandle.storage
            
            local oSpans = outStore:GetSpans(out.offset + wrS * 4, (wrE - wrS) * 4)
            
            local oBuf: buffer?, oOff: number = nil, 0
            
            if #oSpans == 1 and oSpans[1].length == (wrE - wrS) * 4 then
                oBuf = oSpans[1].buffer
                oOff = oSpans[1].offset - wrS * 4
            end
            
            -- Task 174ed: the same chunk-map direct writer matmul uses, so a multi-span
            -- addmm output goes straight into storage instead of an M*N Lua table.
            local oChunks = nil
            if oBuf == nil and rawget(_G, "__lewaTorchGemmChunkSlow") ~= true
                and wrS % N == 0 and wrE % N == 0 then
                oChunks = makeChunkMap(oSpans, wrE - wrS, 4)
            end
            local oFlat: {number}? = if oBuf == nil and oChunks == nil then table.create(wrE - wrS, 0) else nil
            local stats = rawget(_G, "__lewaTorchGemmStats")
            if type(stats) ~= "table" then
                stats = { directRows = 0, tableRows = 0, genericRows = 0, chunkRows = 0 }
                rawset(_G, "__lewaTorchGemmStats", stats)
            end
            if oBuf ~= nil then
                stats.directRows += 1
            elseif oChunks ~= nil then
                stats.directRows += 1
                stats.chunkRows = (stats.chunkRows or 0) + 1
            else
                stats.tableRows += 1
            end
            
            gemmAccum(aGeom, m2, K, N, oFlat, wrS, wrE, oBuf, oOff, wrS, 4, readF, buffer.writef32, oChunks)
            
            -- beta == 0 never reads self; a row-broadcast self (stride 0 across
            -- rows, e.g. bias:expand) keeps a single row instead of M copies.
            local useSelf = beta ~= 0
            
            -- Sweep fix: expand gives a size-1 column strides {0,0}; that is still one row
            -- broadcast across M rows. A {0,0} row is a scalar repeated N times.
            local rowMode = useSelf and selfT.strides[1] == 0 and (selfT.strides[2] == 1 or selfT.shape[2] == 1 or selfT.strides[2] == 0)
            
            local sRow = table.create(if rowMode then N else 0)
            
            -- Task 81b: a full self (e.g. the zero matrix an addmm backward uses) must
            -- not be flattened into an M*N Lua table; contiguous f32 self is read
            -- straight from storage instead.
            local r1 = wrS // N
            
            local r2 = (wrE - 1) // N
            
            -- Task 81c: a full self (the zero matrix an addmm backward passes) must not be
            -- flattened into an M*N Lua table; the loops below visit self in increasing order,
            -- so a forward span cursor reads it straight from chunked storage.
            local sSpans = nil
            
            -- Sweep fix: only a contiguous self has rows in storage order; a transpose
            -- view must go through the logical flatten path below.
            if useSelf and not rowMode and selfT.dtype == f32
                and StrideMod.IsContiguous(selfT.shape, selfT.strides) then
                sSpans = selfT._storageHandle.storage:GetSpans(selfT.offset + r1 * N * 4, (r2 - r1 + 1) * N * 4)
            end
            
            local sFlat = table.create(if useSelf and not rowMode and sSpans == nil then (r2 - r1 + 1) * N else 0)
            local sBase = r1 * N
            
            if rowMode then
                if selfT.shape[2] == 1 or selfT.strides[2] == 0 then
                    local one = table.create(1)
                    flatSeq(selfT._storageHandle.storage, selfT.offset, 1, 4, readF, one)
                    for jj = 1, N do sRow[jj] = one[1] end
                else
                    flatSeq(selfT._storageHandle.storage, selfT.offset, N, 4, readF, sRow)
                end
            elseif useSelf and sSpans == nil then
                local idx = 0
                for i = r1, r2 do
                    for j = 1, N do
                        idx += 1
                        sFlat[idx] = selfT:get({ i + 1, j })
                    end
                end
            end
            
            local sIdx = 1
            
            local nSpans = if sSpans ~= nil then #sSpans else 0
            
            local sBufS: buffer? = nil
            
            local sOffS = 0
            
            local sRemS = 0
            
            if nSpans > 0 then
                local sp = sSpans[1]
                sBufS, sOffS, sRemS = sp.buffer, sp.offset, sp.length
            end
            
            local writeF = buffer.writef32
            
            local tbl = oFlat :: {number}
            
            local wbuf = oBuf
            
            local off = oOff
            
            local cbufsOut: {buffer}? = nil
            local coffsOut: {number}? = nil
            local cchunkOut = 0
            local cesOut = 4
            if oChunks ~= nil then
                cbufsOut = oChunks.bufs
                coffsOut = oChunks.offs
                cchunkOut = oChunks.chunk
                cesOut = oChunks.es or 4
            end
            
            for ii = r1, r2 do
                local oRow = ii * N
                if wbuf ~= nil then
                    local w = wbuf :: buffer
                    if useSelf and rowMode then
                        for jj = 0, N - 1 do
                            local ob = off + (oRow + jj) * 4
                            writeF(w, ob, alpha * readF(w, ob) + beta * sRow[jj + 1])
                        end
                    elseif useSelf and nSpans > 0 then
                        for jj = 0, N - 1 do
                            local ob = off + (oRow + jj) * 4
                            local sv2 = readF(sBufS :: buffer, sOffS)
                            sOffS += 4
                            sRemS -= 4
                            if sRemS <= 0 and sIdx < nSpans then
                                sIdx += 1
                                local sp = sSpans[sIdx]
                                sBufS, sOffS, sRemS = sp.buffer, sp.offset, sp.length
                            end
                            writeF(w, ob, alpha * readF(w, ob) + beta * sv2)
                        end
                    elseif useSelf then
                        for jj = 0, N - 1 do
                            local ob = off + (oRow + jj) * 4
                            writeF(w, ob, alpha * readF(w, ob) + beta * sFlat[oRow - sBase + jj + 1])
                        end
                    else
                        for jj = 0, N - 1 do
                            local ob = off + (oRow + jj) * 4
                            writeF(w, ob, alpha * readF(w, ob))
                        end
                    end
                elseif cbufsOut ~= nil then
                    local cbs = cbufsOut :: {buffer}
                    local cos = coffsOut :: {number}
                    if useSelf and rowMode then
                        for jj = 0, N - 1 do
                            local rel = oRow - wrS + jj
                            local ci = rel // cchunkOut
                            local cb = cbs[ci + 1]
                            local co = cos[ci + 1] + (rel - ci * cchunkOut) * cesOut
                            writeF(cb, co, alpha * readF(cb, co) + beta * sRow[jj + 1])
                        end
                    elseif useSelf and nSpans > 0 then
                        for jj = 0, N - 1 do
                            local rel = oRow - wrS + jj
                            local ci = rel // cchunkOut
                            local cb = cbs[ci + 1]
                            local co = cos[ci + 1] + (rel - ci * cchunkOut) * cesOut
                            local sv2 = readF(sBufS :: buffer, sOffS)
                            sOffS += 4
                            sRemS -= 4
                            if sRemS <= 0 and sIdx < nSpans then
                                sIdx += 1
                                local sp = sSpans[sIdx]
                                sBufS, sOffS, sRemS = sp.buffer, sp.offset, sp.length
                            end
                            writeF(cb, co, alpha * readF(cb, co) + beta * sv2)
                        end
                    elseif useSelf then
                        for jj = 0, N - 1 do
                            local rel = oRow - wrS + jj
                            local ci = rel // cchunkOut
                            local cb = cbs[ci + 1]
                            local co = cos[ci + 1] + (rel - ci * cchunkOut) * cesOut
                            writeF(cb, co, alpha * readF(cb, co) + beta * sFlat[oRow - sBase + jj + 1])
                        end
                    else
                        for jj = 0, N - 1 do
                            local rel = oRow - wrS + jj
                            local ci = rel // cchunkOut
                            local cb = cbs[ci + 1]
                            local co = cos[ci + 1] + (rel - ci * cchunkOut) * cesOut
                            writeF(cb, co, alpha * readF(cb, co))
                        end
                    end
                elseif useSelf and rowMode then
                    for jj = 0, N - 1 do
                        local s1 = oRow - wrS + jj + 1
                        tbl[s1] = alpha * tbl[s1] + beta * sRow[jj + 1]
                    end
                elseif useSelf and nSpans > 0 then
                    for jj = 0, N - 1 do
                        local s1 = oRow - wrS + jj + 1
                        local sv2 = readF(sBufS :: buffer, sOffS)
                        sOffS += 4
                        sRemS -= 4
                        if sRemS <= 0 and sIdx < nSpans then
                            sIdx += 1
                            local sp = sSpans[sIdx]
                            sBufS, sOffS, sRemS = sp.buffer, sp.offset, sp.length
                        end
                        tbl[s1] = alpha * tbl[s1] + beta * sv2
                    end
                elseif useSelf then
                    for jj = 0, N - 1 do
                        local s1 = oRow - wrS + jj + 1
                        tbl[s1] = alpha * tbl[s1] + beta * sFlat[oRow - sBase + jj + 1]
                    end
                else
                    for jj = 0, N - 1 do
                        local s1 = oRow - wrS + jj + 1
                        tbl[s1] = alpha * tbl[s1]
                    end
                end
            end
            
            if oFlat ~= nil then
                storeF32Slice(out, wrS, wrE - wrS, oFlat, 4, nil, 0)
            end
            return
        end
        -- Task 174ar: float64 addmm with an expanded bias view spent ~1.4 s per
        -- 16x128 call in the per-element fallback. Read operands/bias rows into
        -- flat arrays once, run a k-outer multiply loop, and store the result in
        -- one span sweep. The loop order and alpha/beta expression match the
        -- generic path, so results stay bit-identical.
        local f64 = Enums.DType.Float64
        local wrS, wrE = 0, total
        if ctx.workRange then
            wrS = ctx.workRange[1]
            wrE = ctx.workRange[2]
        end
        local f64RowsAligned = wrS % N == 0 and wrE % N == 0
        if total > 0 and M * K > 0 and K * N > 0 and f64RowsAligned
            and selfT.dtype == f64 and m1.dtype == f64 and m2.dtype == f64 and out.dtype == f64
            and StrideMod.IsContiguous(out.shape, out.strides) and forcePathAdd ~= "loop" then
            local stats = rawget(_G, "__lewaTorchGemmStats")
            if type(stats) ~= "table" then
                stats = { directRows = 0, tableRows = 0, genericRows = 0, chunkRows = 0 }
                rawset(_G, "__lewaTorchGemmStats", stats)
            end
            stats.f64Rows = (stats.f64Rows or 0) + 1
            local readF64 = buffer.readf64
            local aFlat = table.create(M * K)
            local bFlat = table.create(K * N)
            Store.readFlatInto(m1, aFlat)
            Store.readFlatInto(m2, bFlat)
            local useSelf = beta ~= 0
            local rowMode = useSelf and selfT.strides[1] == 0
                and (selfT.shape[2] == 1 or selfT.strides[2] == 0 or selfT.strides[2] == 1)
            local sRow: {number}? = nil
            local sScalar: number? = nil
            local sFlat: {number}? = nil
            if useSelf then
                if rowMode then
                    if selfT.shape[2] == 1 or selfT.strides[2] == 0 then
                        local one = table.create(1)
                        Store.readRangeInto(selfT._storageHandle.storage, selfT.offset, 1, 8, readF64, one)
                        sScalar = one[1]
                    else
                        sRow = table.create(N)
                        Store.readRangeInto(selfT._storageHandle.storage, selfT.offset, N, 8, readF64, sRow)
                    end
                else
                    sFlat = table.create(M * N)
                    Store.readFlatInto(selfT, sFlat)
                end
            end
            local r1 = wrS // N
            local r2 = (wrE - 1) // N
            local nRows = r2 - r1 + 1
            local vals = table.create(nRows * N, 0)
            for i = r1, r2 do
                local aBase = i * K + 1
                local vBase = (i - r1) * N + 1
                local oBase = i * N + 1
                for k = 0, K - 1 do
                    local av = aFlat[aBase + k]
                    if av ~= 0 then
                        local bBase = k * N + 1
                        for j = 0, N - 1 do
                            vals[vBase + j] += av * bFlat[bBase + j]
                        end
                    end
                end
                if useSelf then
                    if rowMode then
                        if sScalar ~= nil then
                            local sv = sScalar :: number
                            local bScale = beta * sv
                            for j = 0, N - 1 do
                                vals[vBase + j] = alpha * vals[vBase + j] + bScale
                            end
                        else
                            local sr = sRow :: {number}
                            for j = 0, N - 1 do
                                vals[vBase + j] = alpha * vals[vBase + j] + beta * sr[j + 1]
                            end
                        end
                    else
                        local sf = sFlat :: {number}
                        for j = 0, N - 1 do
                            vals[vBase + j] = alpha * vals[vBase + j] + beta * sf[oBase + j]
                        end
                    end
                else
                    for j = 0, N - 1 do
                        vals[vBase + j] = alpha * vals[vBase + j]
                    end
                end
            end
            Store.storeSlice(out, wrS, nRows * N, vals)
            return
        end
        -- Generic path: per-element, any dtype and strided layouts.
        local s, e = 0, total
        if ctx.workRange then
            s = ctx.workRange[1]
            e = ctx.workRange[2]
        end
        local stats = rawget(_G, "__lewaTorchGemmStats")
        if type(stats) ~= "table" then
            stats = { directRows = 0, tableRows = 0, genericRows = 0, chunkRows = 0 }
            rawset(_G, "__lewaTorchGemmStats", stats)
        end
        stats.genericRows = (stats.genericRows or 0) + 1
        for li = s, e - 1 do
            local i = li // N
            local j = li % N
            local sum = 0
            for k = 0, K - 1 do
                sum += m1:get({i + 1, k + 1}) * m2:get({k + 1, j + 1})
            end
            if beta ~= 0 then
                sum = alpha * sum + beta * selfT:get({i + 1, j + 1})
            else
                sum = alpha * sum
            end
            out:set_({i + 1, j + 1}, sum)
        end
    end,
}
Registry.Register(addmmKernel)
local diagKernel: Kernel = {
    name="diag",
    kind=Enums.KernelKind.Generic,
    signature={operation="diag", dtype=nil, device=Enums.Device.CPU, inputCount=1, outputCount=1, kind=Enums.KernelKind.Generic},
    canExecute=function() return true end,
    execute=function(_, ctx: KernelContext)
        local t = ctx.inputs[1] :: Types.Tensor
        local k = ctx.execution.offset or 0
        local out = ctx.outputs[1] :: Types.Tensor
        if not out then
            local def = OperationMod.Get("diag")
            assert(def ~= nil, "diag op not registered")
            out = Tensor.new(def.inferShape(ctx.inputs, ctx.execution), {dtype=t.dtype})
            ctx.outputs[1]=out
        end
        if t.ndim == 2 then
            local len = out.numel
            local s, e = 0, len
            if ctx.workRange then s=ctx.workRange[1];e=ctx.workRange[2] end
            for li=s,e-1 do
                local i = li + 1
                local r, c
                if k >= 0 then r, c = i, i + k else r, c = i - k, i end
                out:set_({i}, t:get({r, c}))
            end
        else
            out:zero_()
            local n = t.shape[1]
            for i=1,n do
                local r, c
                if k >= 0 then r, c = i, i + k else r, c = i - k, i end
                out:set_({r, c}, t:get({i}))
            end
        end
    end,
}
Registry.Register(diagKernel)
local function makeTriKernel(opName: string, isUpper: boolean): Kernel
    local kernel: Kernel = {
        name=opName,
        kind=Enums.KernelKind.Generic,
        signature={operation=opName, dtype=nil, device=Enums.Device.CPU, inputCount=1, outputCount=1, kind=Enums.KernelKind.Generic},
        canExecute=function() return true end,
        execute=function(_, ctx: KernelContext)
            local t = ctx.inputs[1] :: Types.Tensor
            local k = ctx.execution.k or 0
            local out = ctx.outputs[1] :: Types.Tensor
            if not out then
                out = Tensor.new(t.shape, {dtype=t.dtype})
                ctx.outputs[1]=out
            end
            local strides = StrideMod.Contiguous(t.shape)
            local nd = #t.shape
            local s, e = 0, t.numel
            if ctx.workRange then s=ctx.workRange[1];e=ctx.workRange[2] end
            for li=s,e-1 do
                local rem = li
                local r, c = 0, 0
                for d=1,nd do
                    local coord = math.floor(rem / strides[d])
                    rem -= coord * strides[d]
                    if d == nd - 1 then r = coord elseif d == nd then c = coord end
                end
                local keep = if isUpper then (c - r) >= k else (c - r) <= k
                if keep then
                    local idx: {number} = table.create(nd, 1)
                    local rr = li
                    for d=1,nd do
                        local coord = math.floor(rr / strides[d])
                        rr -= coord * strides[d]
                        idx[d] = coord + 1
                    end
                    out:set_(idx, t:get(idx))
                else
                    local idx0: {number} = table.create(nd, 1)
                    local rr0 = li
                    for d=1,nd do
                        local coord = math.floor(rr0 / strides[d])
                        rr0 -= coord * strides[d]
                        idx0[d] = coord + 1
                    end
                    out:set_(idx0, 0)
                end
            end
        end,
    }
    return kernel
end
Registry.Register(makeTriKernel("triu", true))
Registry.Register(makeTriKernel("tril", false))
local crossKernel: Kernel = {
    name="cross",
    kind=Enums.KernelKind.Generic,
    signature={operation="cross", dtype=nil, device=Enums.Device.CPU, inputCount=2, outputCount=1, kind=Enums.KernelKind.Generic},
    canExecute=function() return true end,
    execute=function(_, ctx: KernelContext)
        local a = ctx.inputs[1] :: Types.Tensor
        local b = ctx.inputs[2] :: Types.Tensor
        local out = ctx.outputs[1] :: Types.Tensor
        if not out then
            out = Tensor.new(a.shape, {dtype=a.dtype})
            ctx.outputs[1]=out
        end
        local strides = StrideMod.Contiguous(a.shape)
        local nd = #a.shape
        -- The body below takes components 0,1,2 of the last axis, so any other length used to index past the tensor and
        -- produce a wrong value rather than an error. State the contract instead of inferring it from the arithmetic.
        assert(a.shape[nd] == 3, "cross expects 3-vectors along the last dimension, got " .. tostring(a.shape[nd]))
        assert(b.shape[nd] == 3, "cross expects both operands to end in a 3-vector")
        local s, e = 0, a.numel
        if ctx.workRange then s=ctx.workRange[1];e=ctx.workRange[2] end
        if e <= s then return end
        -- Task 596: this was the last kernel without a fast path, and it was the worst shape of loop in the module - four
        -- index tables allocated per element, six :get plus one :set_. A cross product is arithmetic on consecutive groups of
        -- three, so the F32 path reads each operand once and writes the result once through Store.
        local fast = a.dtype == Enums.DType.Float32 and b.dtype == Enums.DType.Float32 and out.dtype == Enums.DType.Float32
        if fast then
            local aFlat = Store.readFlat(a)
            local bFlat = Store.readFlat(b)
            local oFlat = table.create(out.numel)
            -- Per output element this would be six table reads that all three components share, and measurement said that
            -- costs ~358 ns/element. Walking vectors instead makes it two reads per output element (six per group of three)
            -- and removes the modulo from the inner work, so the arithmetic runs on locals.
            local firstV = s - s % 3
            local lastV = (e - 1) - (e - 1) % 3
            for g = firstV, lastV, 3 do
                local a0, a1, a2 = aFlat[g + 1], aFlat[g + 2], aFlat[g + 3]
                local b0, b1, b2 = bFlat[g + 1], bFlat[g + 2], bFlat[g + 3]
                local x = a1 * b2 - a2 * b1
                local y = a2 * b0 - a0 * b2
                local z = a0 * b1 - a1 * b0
                if g >= s and g + 1 <= e and g + 1 >= s then oFlat[g + 1] = x end
                if g + 1 >= s and g + 1 <= e - 1 then oFlat[g + 2] = y end
                if g + 2 >= s and g + 2 <= e - 1 then oFlat[g + 3] = z end
            end
            Store.storeFlat(out, s, e - s, oFlat)
            return
        end
        -- Generic path: any dtype and any layout, still the reference implementation.
        for li=s,e-1 do
            local idx: {number} = table.create(nd, 1)
            local rem = li
            for d=1,nd do
                local coord = math.floor(rem / strides[d])
                rem -= coord * strides[d]
                idx[d] = coord + 1
            end
            local comp = idx[nd] - 1
            local ia0 = table.clone(idx); ia0[nd]=1
            local ia1 = table.clone(idx); ia1[nd]=2
            local ia2 = table.clone(idx); ia2[nd]=3
            local a0, a1, a2 = a:get(ia0), a:get(ia1), a:get(ia2)
            local b0, b1, b2 = b:get(ia0), b:get(ia1), b:get(ia2)
            local v = if comp == 0 then a1*b2-a2*b1 elseif comp == 1 then a2*b0-a0*b2 else a0*b1-a1*b0
            out:set_(idx, v)
        end
    end,
}
Registry.Register(crossKernel)
local kronKernel: Kernel = {
    name="kron",
    kind=Enums.KernelKind.Generic,
    signature={operation="kron", dtype=nil, device=Enums.Device.CPU, inputCount=2, outputCount=1, kind=Enums.KernelKind.Generic},
    canExecute=function() return true end,
    execute=function(_, ctx: KernelContext)
        local a = ctx.inputs[1] :: Types.Tensor
        local b = ctx.inputs[2] :: Types.Tensor
        assert(a.ndim==2 and b.ndim==2, "kron v1 expects 2D tensors")
        local m1, m2 = a.shape[1], a.shape[2]
        local n1, n2 = b.shape[1], b.shape[2]
        local R, C = m1 * n1, m2 * n2
        local out = ctx.outputs[1] :: Types.Tensor
        if not out then
            out = Tensor.new({R, C}, {dtype=a.dtype})
            ctx.outputs[1]=out
        end
        local total = R * C
        local s, e = 0, total
        if ctx.workRange then s=ctx.workRange[1];e=ctx.workRange[2] end
        -- Task 594: same cost model as cdist/pdist. Kron touched a:get, b:get and out:set_ per output element plus four
        -- integer divisions; hoist both operands into flat arrays, decode the indices on the cheap, and reuse one table.
        -- Task 615: kron read through the public to_table while its siblings use Store; readFlat is the same logical order (it
        -- normalises a strided input first) but goes through the span primitive, so the op is on the same path as the others.
        local at = Store.readFlat(a)
        local bt = Store.readFlat(b)
        local oFlat = table.create(total)
        for li=s,e-1 do
            local r0 = math.floor(li / C)
            local c0 = li % C
            local i1 = math.floor(r0 / n1)
            local j1 = r0 % n1
            local i2 = math.floor(c0 / n2)
            local j2 = c0 % n2
            oFlat[li + 1] = at[i1 * m2 + i2 + 1] * bt[j1 * n2 + j2 + 1]
        end
        Store.storeFlat(out, s, e - s, oFlat)
    end,
}
Registry.Register(kronKernel)
local cdistKernel: Kernel = {
    name="cdist",
    kind=Enums.KernelKind.Generic,
    signature={operation="cdist", dtype=nil, device=Enums.Device.CPU, inputCount=2, outputCount=1, kind=Enums.KernelKind.Generic},
    canExecute=function() return true end,
    execute=function(_, ctx: KernelContext)
        local a = ctx.inputs[1] :: Types.Tensor
        local b = ctx.inputs[2] :: Types.Tensor
        local p = ctx.execution.p or 2
        assert(p > 0, "cdist p must be > 0")
        local P, M, R = a.shape[1], a.shape[2], b.shape[1]
        local out = ctx.outputs[1] :: Types.Tensor
        if not out then
            out = Tensor.new({P, R}, {dtype=a.dtype})
            ctx.outputs[1]=out
        end
        local total = P * R
        local s, e = 0, total
        if ctx.workRange then s=ctx.workRange[1];e=ctx.workRange[2] end
        -- Task 589: hoist both operands into flat Lua arrays once and write results through one reused index table. The old
        -- version called a:get, b:get and out:set_ per element, each a full dispatch (~2 us): 551 ms for the 4096 pairs of a
        -- 64x64x32 cdist. p = 1 and p = 2 skip the pow, which was most of the remaining arithmetic.
        -- Task 615: cdist went to Store for p == 2 but fell back to the public to_table for every other p - the same operand
        -- read as kron and pdist, in the same kernel. One read for both branches.
        local at = Store.readFlat(a)
        local bt = Store.readFlat(b)
        local oFlat = table.create(total)
        if p == 2 then
            -- Task 599: two forms, chosen by a measured crossover. The GEMM form (|a|^2 + |b|^2 - 2ab through the same
            -- blocked kernel matmul uses) loses at small shapes because the norms and the combine are extra passes, and wins
            -- as P*R*M grows: 64x64x32 was 10.0 ms gemm vs 8.8 ms loop, 128x128x64 was 36.3 vs 44.5, 256x256x64 was 83.7 vs
            -- 120.1 (p=1 at the same shape, the closest loop baseline). 500k MACs sits between the first two.
            if P * R * M >= 500000 and a.dtype == Enums.DType.Float32 and b.dtype == Enums.DType.Float32 then
                local aFlat = Store.readFlat(a)
                local bFlat = Store.readFlat(b)
                local an = table.create(P)
                for i = 0, P - 1 do
                    local acc = 0
                    local base = i * M
                    for k = 1, M do
                        local v = aFlat[base + k]
                        acc += v * v
                    end
                    an[i + 1] = acc
                end
                local bn = table.create(R)
                for j = 0, R - 1 do
                    local acc = 0
                    local base = j * M
                    for k = 1, M do
                        local v = bFlat[base + k]
                        acc += v * v
                    end
                    bn[j + 1] = acc
                end
                local dot = table.create(total, 0)
                gemmAccumNT(aGeomFromFlat(aFlat, P * M), b:transpose(1, 2), M, R, dot, s, e, nil, nil, 0)
                for i = 0, P - 1 do
                    local rowBase = i * R
                    local ai = an[i + 1]
                    for j = 0, R - 1 do
                        local acc = ai + bn[j + 1] - 2 * dot[rowBase + j + 1]
                        if acc < 0 then acc = 0 end
                        oFlat[rowBase + j + 1] = math.sqrt(acc)
                    end
                end
                if rawequal(a, b) then
                    for d = 0, math.min(P, R) - 1 do
                        local li = d * R + d
                        if li >= s and li < e then oFlat[li + 1] = 0 end
                    end
                end
            else
                local at = Store.readFlat(a)
                local bt = Store.readFlat(b)
                for li = s, e - 1 do
                    local i = li // R
                    local j = li % R
                    local ab = i * M
                    local bb = j * M
                    local acc = 0
                    for k = 1, M do
                        local d = at[ab + k] - bt[bb + k]
                        acc += d * d
                    end
                    oFlat[li + 1] = math.sqrt(acc)
                end
                if rawequal(a, b) then
                    for d = 0, math.min(P, R) - 1 do
                        local li = d * R + d
                        if li >= s and li < e then oFlat[li + 1] = 0 end
                    end
                end
            end
        elseif p == 1 then
            for li=s,e-1 do
                local i = math.floor(li / R)
                local j = li % R
                local ab = i * M
                local bb = j * M
                local acc = 0
                for k=1,M do
                    acc += math.abs(at[ab + k] - bt[bb + k])
                end
                oFlat[li + 1] = acc
            end
        else
            local inv = 1 / p
            for li=s,e-1 do
                local i = math.floor(li / R)
                local j = li % R
                local ab = i * M
                local bb = j * M
                local acc = 0
                for k=1,M do
                    acc += math.abs(at[ab + k] - bt[bb + k]) ^ p
                end
                oFlat[li + 1] = acc ^ inv
            end
        end
        Store.storeFlat(out, s, e - s, oFlat)
    end,
}
Registry.Register(cdistKernel)
local pdistKernel: Kernel = {
    name="pdist",
    kind=Enums.KernelKind.Generic,
    signature={operation="pdist", dtype=nil, device=Enums.Device.CPU, inputCount=1, outputCount=1, kind=Enums.KernelKind.Generic},
    canExecute=function() return true end,
    execute=function(_, ctx: KernelContext)
        local x = ctx.inputs[1] :: Types.Tensor
        local p = ctx.execution.p or 2
        assert(p > 0, "pdist p must be > 0")
        local N, M = x.shape[1], x.shape[2]
        local total = (N * (N - 1)) / 2
        local out = ctx.outputs[1] :: Types.Tensor
        if not out then
            out = Tensor.new({total}, {dtype=x.dtype})
            ctx.outputs[1]=out
        end
        local s, e = 0, total
        if ctx.workRange then s=ctx.workRange[1];e=ctx.workRange[2] end
        -- Task 589: same treatment as cdist - hoist the rows into one flat array, replace the per-pair triangular decode
        -- (an O(N) while loop every iteration) with a prefix-offset table, and keep one reusable index table for writes.
        -- Task 615: same conversion as kron - pdist reads through Store like cdist does.
        local xt = Store.readFlat(x)
        local starts = table.create(N)
        local run = 0
        for i = 0, N - 2 do
            starts[i] = run
            run += (N - 1) - i
        end
        local oFlat = table.create(total)
        local i0 = 0
        for li=s,e-1 do
            while i0 < N - 2 and li >= starts[i0 + 1] do
                i0 += 1
            end
            local j0 = i0 + 1 + (li - starts[i0])
            local ab = i0 * M
            local bb = j0 * M
            local acc = 0
            if p == 2 then
                for k=1,M do
                    local d = xt[ab + k] - xt[bb + k]
                    acc += d * d
                end
                acc = math.sqrt(acc)
            elseif p == 1 then
                for k=1,M do
                    acc += math.abs(xt[ab + k] - xt[bb + k])
                end
            else
                for k=1,M do
                    acc += math.abs(xt[ab + k] - xt[bb + k]) ^ p
                end
                acc = acc ^ (1 / p)
            end
            oFlat[li + 1] = acc
        end
        Store.storeFlat(out, s, e - s, oFlat)
    end,
}
Registry.Register(pdistKernel)
local dotKernel: Kernel = {
    name="dot",
    kind=Enums.KernelKind.Generic,
    signature={operation="dot", dtype=nil, device=Enums.Device.CPU, inputCount=2, outputCount=1, kind=Enums.KernelKind.Generic},
    canExecute=function() return true end,
    execute=function(_, ctx: KernelContext)
        local a = ctx.inputs[1] :: Types.Tensor
        local b = ctx.inputs[2] :: Types.Tensor
        assert(a.ndim == 1 and b.ndim == 1 and a.shape[1] == b.shape[1], "dot expects same-length 1D vectors")
        local n = a.shape[1]
        local out = ctx.outputs[1] :: Types.Tensor
        if not out then
            out = Tensor.new({1}, {dtype=a.dtype})
            ctx.outputs[1] = out
        end
        local fast = a.dtype == Enums.DType.Float32 and b.dtype == Enums.DType.Float32 and out.dtype == Enums.DType.Float32 and StrideMod.IsContiguous(out.shape, out.strides)
        if fast then
            local aFlat = table.create(n)
            local bFlat = table.create(n)
            flattenF32(a, aFlat)
            flattenF32(b, bFlat)
            local acc = 0
            for i = 1, n do
                acc += aFlat[i] * bFlat[i]
            end
            local res = table.create(1)
            res[1] = acc
            storeF32Slice(out, 0, 1, res)
            return
        end
        local acc = 0
        for i = 1, n do
            acc += a:get({i}) * b:get({i})
        end
        out:set_({1}, acc)
    end,
}
Registry.Register(dotKernel)
local bilinearKernel: Kernel = {
    name="bilinear",
    kind=Enums.KernelKind.Generic,
    signature={operation="bilinear", dtype=nil, device=Enums.Device.CPU, inputCount=4, outputCount=1, kind=Enums.KernelKind.Generic},
    canExecute=function() return true end,
    execute=function(_, ctx: KernelContext)
        local x1 = ctx.inputs[1] :: Types.Tensor
        local x2 = ctx.inputs[2] :: Types.Tensor
        local w = ctx.inputs[3] :: Types.Tensor
        local biasRaw = ctx.inputs[4]
        local bias: Types.Tensor? = if biasRaw ~= nil then biasRaw :: Types.Tensor else nil
        local B, I1, I2, O = x1.shape[1], x1.shape[2], x2.shape[2], w.shape[1]
        local out = ctx.outputs[1] :: Types.Tensor
        if not out then
            out = Tensor.new({B, O}, {dtype=x1.dtype})
            ctx.outputs[1]=out
        end
        local total = B * O
        local s, e = 0, total
        if ctx.workRange then s=ctx.workRange[1];e=ctx.workRange[2] end
        -- Task 627: the fast path. Every MAC used to cost three tensor :get calls (w, x2 and the x1 hoist), which made this kernel
        -- 71.72 ms for a 2x16x16x8 case - slower than the backward it sits next to. Flat reads and one storeFlat take it to the same class
        -- as kron's path. Bounds and semantics are unchanged: same summation order (bias first, then i, then j), same zero-skip on x1,
        -- same workRange.
        do
            local TensorStride = require(script.Parent.Parent.Core.Tensor.Stride)
            local f32 = Enums.DType.Float32
            if x1.dtype == f32 and x2.dtype == f32 and w.dtype == f32 and out.dtype == f32
                and TensorStride.IsContiguous(x1.shape, x1.strides) and TensorStride.IsContiguous(x2.shape, x2.strides)
                and TensorStride.IsContiguous(w.shape, w.strides) and TensorStride.IsContiguous(out.shape, out.strides) then
                local StoreM = require(script.Parent.Parent.Kernels.Store)
                local x1F = StoreM.readFlat(x1)
                local x2F = StoreM.readFlat(x2)
                local wF = StoreM.readFlat(w)
                local bF = if bias ~= nil then StoreM.readFlat(bias) else nil
                local oFlat = table.create(e - s, 0)
                local wPlane = I1 * I2
                for li = s, e - 1 do
                    local b = li // O + 1
                    local o = li % O + 1
                    local acc = if bF ~= nil then bF[o] else 0
                    local x1Base = (b - 1) * I1
                    local x2Base = (b - 1) * I2
                    local wBase = (o - 1) * wPlane
                    for i = 1, I1 do
                        local a = x1F[x1Base + i]
                        if a ~= 0 then
                            local wRow = wBase + (i - 1) * I2
                            for j = 1, I2 do
                                acc += a * wF[wRow + j] * x2F[x2Base + j]
                            end
                        end
                    end
                    oFlat[li - s + 1] = acc
                end
                StoreM.storeFlat(out, s, e - s, oFlat)
                return
            end
        end
        for li=s,e-1 do
            local b = math.floor(li / O) + 1
            local o = (li % O) + 1
            local acc = if bias ~= nil then bias:get({o}) else 0
            for i=1,I1 do
                local a = x1:get({b, i})
                if a ~= 0 then
                    for j=1,I2 do
                        acc += a * w:get({o, i, j}) * x2:get({b, j})
                    end
                end
            end
            out:set_({b, o}, acc)
        end
    end,
}
Registry.Register(bilinearKernel)
return {}