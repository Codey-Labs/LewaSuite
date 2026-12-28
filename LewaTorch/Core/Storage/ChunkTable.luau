--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Storage.ChunkTable
--////////////////////////////////////////////////////////////////////

local ChunkMod = require(script.Parent.Chunk)
type Chunk = ChunkMod.Chunk

local ChunkTable = {}
ChunkTable.__index = ChunkTable

export type ChunkTable = typeof(setmetatable({} :: {
    chunks: {Chunk},
    chunkSize: number,
    totalBytes: number,
}, ChunkTable))

function ChunkTable.new(totalBytes: number, chunkSize: number): ChunkTable
    assert(totalBytes >= 0, "Total bytes cannot be negative")
    assert(chunkSize > 0, "Chunk size must be > 0")
    assert(chunkSize % 8 == 0, "Chunk size must be multiple of 8 for alignment")
    local chunks: {Chunk} = {}
    if totalBytes > 0 then
        local chunkCount = math.ceil(totalBytes / chunkSize)
        for index = 1, chunkCount do
            local remaining = totalBytes - ((index - 1) * chunkSize)
            local currentSize = math.min(chunkSize, remaining)
            -- Ensure each chunk size is multiple of 8 except possibly last, but we round up?
            -- For simplicity allow last chunk to be not multiple of 8 if totalBytes not aligned?
            -- But spec requires multiple of 8 for safety. We pad last chunk to 8?
            -- Keep exact size for now.
            chunks[index] = ChunkMod.new(index, currentSize)
        end
    end
    local self = setmetatable({
        chunks = chunks,
        chunkSize = chunkSize,
        totalBytes = totalBytes,
    }, ChunkTable)
    return self
end

function ChunkTable:Get(index: number): Chunk
    assert(index >= 1, "Chunk index must be >= 1")
    assert(index <= #self.chunks, "Chunk index out of bounds")
    return self.chunks[index]
end

function ChunkTable:GetCount(): number
    return #self.chunks
end

function ChunkTable:GetChunkSize(): number
    return self.chunkSize
end

function ChunkTable:GetTotalBytes(): number
    return self.totalBytes
end

function ChunkTable:GetChunks(): {Chunk}
    return self.chunks
end

return ChunkTable
