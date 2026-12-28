--!strict
--////////////////////////////////////////////////////////////////////
-- Storage.Validation
--////////////////////////////////////////////////////////////////////
local Validation = {}

function Validation.ValidateRange(totalBytes: number, offset: number, length: number)
    assert(offset >= 0, "offset must be >=0")
    assert(length >= 0, "length must be >=0")
    assert(offset + length <= totalBytes, "Storage range exceeds allocation")
end

function Validation.ValidateChunkIndex(count: number, index: number)
    assert(index >= 1 and index <= count, "Chunk index out of bounds")
end

function Validation.ValidateChunkSize(size: number)
    assert(size > 0, "Chunk size must be >0")
    assert(size % 8 == 0, "Chunk size must be multiple of 8")
end

return Validation
