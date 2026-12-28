--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Storage.ChunkedStorage  concrete Storage implementation
--////////////////////////////////////////////////////////////////////

local ChunkTableMod = require(script.Parent.ChunkTable)
type ChunkTable = ChunkTableMod.ChunkTable
local Types = require(script.Parent.Parent.Parent.Types)
type StorageSpan = Types.StorageSpan
type StorageStatistics = Types.StorageStatistics

local ChunkedStorage = {}
ChunkedStorage.__index = ChunkedStorage

export type ChunkedStorage = typeof(setmetatable({} :: {
    _table: ChunkTable,
}, ChunkedStorage))

function ChunkedStorage.new(totalBytes: number, chunkSize: number): ChunkedStorage
    local tbl = ChunkTableMod.new(totalBytes, chunkSize)
    local self = setmetatable({
        _table = tbl,
    }, ChunkedStorage)
    return self
end

function ChunkedStorage:GetByteSize(): number
    return self._table:GetTotalBytes()
end

function ChunkedStorage:GetChunkSize(): number
    return self._table:GetChunkSize()
end

function ChunkedStorage:GetChunkCount(): number
    return self._table:GetCount()
end

function ChunkedStorage:GetChunk(index: number)
    local c = self._table:Get(index)
    return {
        index = c:GetIndex(),
        buffer = c:GetBuffer(),
        byteSize = c:GetByteSize(),
    }
end

-- Task 105: single-range resolve without allocating a span table. Returns buffer, offset
-- inside that chunk, or nil when the range crosses a chunk boundary.
function ChunkedStorage:GetSpanAt(byteOffset: number, byteLength: number): (buffer?, number?)
    assert(byteOffset >= 0, "byteOffset must be >=0")
    assert(byteLength > 0, "byteLength must be >0")
    assert(byteOffset + byteLength <= self:GetByteSize(), "Storage range exceeds allocation")
    local chunkSize = self:GetChunkSize()
    local startChunk = math.floor(byteOffset / chunkSize) + 1
    local endChunk = math.floor((byteOffset + byteLength - 1) / chunkSize) + 1
    if startChunk ~= endChunk then return nil, nil end
    local chunk = self._table:Get(startChunk)
    local chunkStartByte = (startChunk - 1) * chunkSize
    if byteOffset + byteLength > chunkStartByte + chunk:GetByteSize() then return nil, nil end
    return chunk:GetBuffer(), byteOffset - chunkStartByte
end
function ChunkedStorage:GetSpans(byteOffset: number, byteLength: number): {StorageSpan}
    assert(byteOffset >= 0, "byteOffset must be >=0")
    assert(byteLength >= 0, "byteLength must be >=0")
    assert(byteOffset + byteLength <= self:GetByteSize(), "Storage range exceeds allocation")
    if byteLength == 0 then
        return {}
    end
    local spans: {StorageSpan} = {}
    local chunkSize = self:GetChunkSize()
    local startChunk = math.floor(byteOffset / chunkSize) + 1
    local endChunk = math.floor((byteOffset + byteLength - 1) / chunkSize) + 1
    for ci = startChunk, endChunk do
        local chunk = self._table:Get(ci)
        local chunkStartByte = (ci - 1) * chunkSize
        local chunkEndByte = chunkStartByte + chunk:GetByteSize()
        local spanStart = math.max(byteOffset, chunkStartByte)
        local spanEnd = math.min(byteOffset + byteLength, chunkEndByte)
        local offsetInChunk = spanStart - chunkStartByte
        local length = spanEnd - spanStart
        table.insert(spans, {
            chunkIndex = ci,
            buffer = chunk:GetBuffer(),
            offset = offsetInChunk,
            length = length,
        })
    end
    return spans
end

function ChunkedStorage:GetStatistics(): StorageStatistics
    return {
        totalBytes = self:GetByteSize(),
        chunkCount = self:GetChunkCount(),
        chunkSize = self:GetChunkSize(),
    }
end

-- For testing convenience: fill all bytes
function ChunkedStorage:GetTable(): ChunkTable
    return self._table
end

return ChunkedStorage
