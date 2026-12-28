--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Storage.SingleChunk  one-buffer Storage for tensors that fit in a single chunk
-- Same interface as ChunkedStorage minus the Chunk/ChunkTable indirection
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Types)

local SingleChunk = {}
SingleChunk.__index = SingleChunk
-- 684: a span for the whole (immutable) buffer is the same two tables every call, and it was
-- 261 B/op of pure garbage. Build it once, freeze it so a caller that mutates a span fails loudly.
local _EMPTY: { Types.StorageSpan } = table.freeze({})
export type SingleChunk = typeof(setmetatable({} :: {
    _buffer: buffer,
    _byteSize: number,
}, SingleChunk))
function SingleChunk.new(byteSize: number): SingleChunk
    assert(byteSize > 0, "SingleChunk requires byteSize > 0")
    return setmetatable({
        _buffer = buffer.create(byteSize),
        _byteSize = byteSize,
    }, SingleChunk)
end
function SingleChunk:GetByteSize(): number
    return self._byteSize
end
function SingleChunk:GetChunkSize(): number
    return self._byteSize
end
function SingleChunk:GetChunkCount(): number
    return 1
end
function SingleChunk:GetChunk(index: number)
    assert(index == 1, "SingleChunk has exactly one chunk")
    return {
        index = 1,
        buffer = self._buffer,
        byteSize = self._byteSize,
    }
end
function SingleChunk:GetBuffer(): buffer
    return self._buffer
end
-- Task 105: single-range resolve without allocating a span table. Same contract as
-- ChunkedStorage:GetSpanAt (asserts out-of-range, returns nil only when the range crosses a
-- chunk boundary; a single chunk never splits a range).
function SingleChunk:GetSpanAt(byteOffset: number, byteLength: number): (buffer?, number?)
    assert(byteOffset >= 0, "byteOffset must be >=0")
    assert(byteLength > 0, "byteLength must be >0")
    assert(byteOffset + byteLength <= self._byteSize, "Storage range exceeds allocation")
    return self._buffer, byteOffset
end
function SingleChunk:GetSpans(byteOffset: number, byteLength: number)
    assert(byteOffset >= 0, "byteOffset must be >=0")
    assert(byteLength >= 0, "byteLength must be >=0")
    assert(byteOffset + byteLength <= self._byteSize, "Storage range exceeds allocation")
    if byteLength == 0 then
        return _EMPTY
    end
    if byteOffset == 0 and byteLength == self._byteSize then
        local cached = rawget(self, '_whole')
        if cached == nil then
            cached = table.freeze({ table.freeze({
                chunkIndex = 1,
                buffer = self._buffer,
                offset = 0,
                length = byteLength,
            }) })
            rawset(self, '_whole', cached)
        end
        return cached
    end
    return {
        {
            chunkIndex = 1,
            buffer = self._buffer,
            offset = byteOffset,
            length = byteLength,
        },
    }
end
function SingleChunk:GetStatistics()
    return {
        totalBytes = self._byteSize,
        chunkCount = 1,
        chunkSize = self._byteSize,
    }
end
return SingleChunk
