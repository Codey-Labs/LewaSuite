--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.SpanIO   shared span helpers (task 228)
--
-- One owner for the flat span helpers copied into Op/ScatterAdd, Op/IndexAdd,
-- Op/Bincount and Op/RepeatInterleave (task 200). Behaviour is identical to
-- the old local copies: readAll walks contiguous Float32 spans once, makeAccessor
-- gives random-access read/write over a contiguous Float32 region by 0-based flat
-- index, copyFlat copies equal-size contiguous Float32 regions span-to-span, and
-- makeWriter writes sequential values into any contiguous dtype span.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local Enums = Types.Enums
local Codec = require(script.Parent.Parent.Parent.DType.Codec)
local DTypeDescriptor = require(script.Parent.Parent.Parent.DType.Descriptor)
local StorageAccess = require(script.Parent.Parent.Parent.Storage.Access)

local SpanIO = {}

-- Whole contiguous f32 region -> table of numbers, 0-based flat positions.
function SpanIO.readAll(t: Types.Tensor, label: string?): { number }
	local tag = label or "SpanIO"
	local total = t.numel
	local vals = table.create(total)
	if total == 0 then return vals end
	local sp = t._storageHandle.storage:GetSpans(t.offset, total * 4)
	local i = 0
	for _, s in ipairs(sp) do
		local buf, off, rem = s.buffer, s.offset, s.length
		while rem >= 4 and i < total do
			i += 1
			vals[i] = buffer.readf32(buf, off)
			off += 4
			rem -= 4
		end
	end
	assert(i == total, tag .. ": span read short (" .. tostring(i) .. "/" .. tostring(total) .. ")")
	return vals
end

-- Random-access reader/writer over a contiguous f32 region, by 0-based flat index.
function SpanIO.makeAccessor(t: Types.Tensor, label: string?)
	local tag = label or "SpanIO"
	local total = t.numel
	if total == 0 then
		return function(_i: number): number
			return 0
		end, function(_i: number, _v: number) end
	end
	local sp = t._storageHandle.storage:GetSpans(t.offset, total * 4)
	local nsp = #sp
	local ci = 1
	local function locate(i0: number): (Types.StorageSpan, number)
		local byteOff = i0 * 4
		local s = sp[ci]
		if byteOff >= s.offset and byteOff + 4 <= s.offset + s.length then
			return s, s.offset + byteOff
		end
		for k = 1, nsp do
			local s2 = sp[k]
			if byteOff >= s2.offset and byteOff + 4 <= s2.offset + s2.length then
				ci = k
				return s2, s2.offset + byteOff
			end
		end
		error(tag .. ": span lookup failed at element " .. tostring(i0))
	end
	return function(i0: number): number
			local s, o = locate(i0)
			return buffer.readf32(s.buffer, o)
		end, function(i0: number, v: number)
			local s, o = locate(i0)
			buffer.writef32(s.buffer, o, v)
		end
end

-- dst := src for two contiguous f32 regions of equal numel, by span copy.
function SpanIO.copyFlat(dst: Types.Tensor, src: Types.Tensor): boolean
	local total = src.numel
	if total ~= dst.numel then return false end
	if total == 0 then return true end
	local need = total * 4
	local sD = dst._storageHandle.storage:GetSpans(dst.offset, need)
	local sS = src._storageHandle.storage:GetSpans(src.offset, need)
	local di, si = 1, 1
	local dS, sS1 = sD[di], sS[si]
	if dS == nil or sS1 == nil then return false end
	local dOff, sOff = dS.offset, sS1.offset
	local dRem, sRem = dS.length, sS1.length
	local copied = 0
	while copied < need do
		local n = math.min(dRem, sRem, need - copied)
		if n <= 0 then return false end
		buffer.copy(dS.buffer, dOff, sS1.buffer, sOff, n)
		copied += n
		dOff += n
		sOff += n
		dRem -= n
		sRem -= n
		if dRem == 0 and copied < need then
			di += 1
			dS = sD[di]
			if dS == nil then return false end
			dOff, dRem = dS.offset, dS.length
		end
		if sRem == 0 and copied < need then
			si += 1
			sS1 = sS[si]
			if sS1 == nil then return false end
			sOff, sRem = sS1.offset, sS1.length
		end
	end
	return true
end

-- Sequential writer over a contiguous tensor's storage span (any codec dtype).
function SpanIO.makeWriter(t: Types.Tensor)
	local bytes = DTypeDescriptor.ByteSize(t.dtype)
	local total = t.numel
	if total == 0 then return function(_: number) end end
	local sp = t._storageHandle.storage:GetSpans(t.offset, total * bytes)
	local si = 1
	local buf, off, rem = sp[1].buffer, sp[1].offset, sp[1].length
	return function(v: number)
		if rem < bytes then
			si += 1
			local s = sp[si]
			buf, off, rem = s.buffer, s.offset, s.length
		end
		Codec.Write(t.dtype, buf, off, v)
		off += bytes
		rem -= bytes
	end
end

-- Dtype-aware whole-region reader (task 229): Float32 keeps the fast f32 span walk;
-- Int64/Float64 go through Codec.Read + DTypeDescriptor.ByteSize, folding wide words.
function SpanIO.readNumbers(t: Types.Tensor, label: string?): { number }
	if t.dtype == Enums.DType.Float32 then return SpanIO.readAll(t, label) end
	local tag = label or "SpanIO"
	local total = t.numel
	local vals = table.create(total)
	if total == 0 then return vals end
	local bytes = DTypeDescriptor.ByteSize(t.dtype)
	local sp = t._storageHandle.storage:GetSpans(t.offset, total * bytes)
	local i = 0
	for _, s in ipairs(sp) do
		local buf, off, rem = s.buffer, s.offset, s.length
		while rem >= bytes and i < total do
			i += 1
			local raw = Codec.Read(t.dtype, buf, off)
			vals[i] = if type(raw) == "table" then StorageAccess.ScalarNumber(t.dtype, raw) else raw
			off += bytes
			rem -= bytes
		end
	end
	assert(i == total, tag .. ": span read short (" .. tostring(i) .. "/" .. tostring(total) .. ")")
	return vals
end

-- Whole-region sequential writer for any codec dtype (task 229; bincount output).
function SpanIO.writeAll(t: Types.Tensor, vals: { number }, label: string?): ()
	local tag = label or "SpanIO"
	local total = t.numel
	if total == 0 then return end
	local bytes = DTypeDescriptor.ByteSize(t.dtype)
	local sp = t._storageHandle.storage:GetSpans(t.offset, total * bytes)
	local i = 0
	for _, s in ipairs(sp) do
		local buf, off, rem = s.buffer, s.offset, s.length
		while rem >= bytes and i < total do
			i += 1
			Codec.Write(t.dtype, buf, off, vals[i] or 0)
			off += bytes
			rem -= bytes
		end
	end
	assert(i == total, tag .. ": span write short (" .. tostring(i) .. "/" .. tostring(total) .. ")")
end

return SpanIO
