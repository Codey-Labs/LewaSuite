--!strict
-- Task 511: one call to checkpoint, one call to resume.
--
-- Restoring needs model, optimizer and scheduler in a fixed order: weights first, then the optimizer state (which owns
-- `lr`, task 505), then the scheduler state. Doing it by hand in the wrong order silently kept the previous lr, which is
-- exactly the bug 505 measured - so the order lives here instead of in a README.
local Checkpoint = {}

local Types = require(script.Parent.Types)
type Tensor = Types.Tensor
type StateDict = Types.StateDict
type CheckpointConfig = Types.CheckpointConfig
type CheckpointState = Types.CheckpointState
type OptimizerState = Types.OptimizerState
type SchedulerState = Types.SchedulerState
type OptimizerStateInput = Types.OptimizerStateInput
type SchedulerStateInput = Types.SchedulerStateInput

-- Minimal structural interfaces keep Checkpoint independent of concrete classes.
type OptimizerLike = {
    state_dict: (self: OptimizerLike) -> OptimizerState,
    load_state_dict: (self: OptimizerLike, incoming: OptimizerStateInput) -> OptimizerLike,
}
type SchedulerLike = {
    state_dict: (self: SchedulerLike) -> SchedulerState,
    load_state_dict: (self: SchedulerLike, incoming: SchedulerStateInput) -> SchedulerLike,
}
type CheckpointOptions = { copy: boolean? }
type CheckpointHandles = {
    model: Types.CheckpointModel,
    opt: OptimizerLike?,
    sched: SchedulerLike?,
}
type ConfigField = "vocab_size" | "block_size" | "n_layer" | "n_head" | "n_embd"
-- Recursive state value accepted by encode/encodeBinary and returned by decode.
export type StateValue = number | string | boolean | Tensor | StateDict | OptimizerState | SchedulerState | CheckpointConfig | CheckpointState | {StateValue} | {[StateValue]: StateValue}

-- Task 519: bump policy, defined while there is exactly one version.
-- Bump FORMAT for any change that would make an older checkpoint load WRONG rather than fail: renaming a state field,
-- changing what a field means, or adding a required field. Adding an optional field that loaders tolerate does not bump.
-- An unknown format is refused rather than migrated: a silent best-effort migration is how a checkpoint becomes a
-- plausible-looking wrong model. Migrations, when they arrive, are explicit functions called before load.
Checkpoint.FORMAT = 1

-- Task 520: `state_dict` holds live tensors (task 199), so a save used to keep training with the model it had
-- snapshotted (measured: 0.05866105 became 0.04866106 after one step). A checkpoint is a snapshot by default.
-- Task 518: a checkpoint from a differently shaped model loaded by key name and then failed inside a forward
-- pass, or silently trained nonsense. NanoGPT exposes these as plain numbers on the model, so a save records them and a
-- load compares them before touching a weight.
local CONFIG_FIELDS: {ConfigField} = { 'vocab_size', 'block_size', 'n_layer', 'n_head', 'n_embd' }

local function modelConfig(model: Types.CheckpointModel): CheckpointConfig?
    local configured = model :: Types.CheckpointModel & CheckpointConfig
    local out: CheckpointConfig = {}
    local found = false
    for _, field in ipairs(CONFIG_FIELDS) do
        local v = configured[field]
        if type(v) == 'number' then
            out[field] = v
            found = true
        end
    end
    return found and out or nil
end

local function describeConfig(cfg: CheckpointConfig): string
    local parts = {}
    for _, field in ipairs(CONFIG_FIELDS) do
        local v = cfg[field]
        if v ~= nil then
            parts[#parts + 1] = field .. '=' .. tostring(v)
        end
    end
    return table.concat(parts, ',')
end

type CloneableState = { clone: (self: CloneableState) -> StateValue, numel: number }

local function snapshot(value: StateValue, seen: {[StateValue]: StateValue}): StateValue
    if type(value) ~= 'table' then
        return value
    end
    local cached = seen[value]
    if cached ~= nil then
        return cached
    end
    local maybeClone = value :: CloneableState
    if type(maybeClone.clone) == 'function' and maybeClone.numel ~= nil then
        return maybeClone:clone()
    end
    local entries = value :: {[StateValue]: StateValue}
    local out: {[StateValue]: StateValue} = {}
    seen[value] = out
    for k, v in pairs(entries) do
        out[k] = snapshot(v, seen)
    end
    return out
end

function Checkpoint.save(model: Types.CheckpointModel, opt: OptimizerLike?, sched: SchedulerLike?, opts: CheckpointOptions?): CheckpointState
    assert(model ~= nil, 'checkpoint.save needs a model')
    assert(type(model) == 'table' and type(model.state_dict) == 'function', 'checkpoint.save needs a model with :state_dict(), got ' .. type(model))
    if opts ~= nil then
        assert(type(opts) == 'table', 'checkpoint.save: opts must be a table, got ' .. type(opts))
        if opts.copy ~= nil then
            assert(type(opts.copy) == 'boolean', 'checkpoint.save: opts.copy must be a boolean, got ' .. type(opts.copy))
        end
    end
    local copy = not (opts ~= nil and opts.copy == false)
    local modelState: StateDict = model:state_dict()
    if type(modelState) ~= 'table' then
        error('checkpoint.save: model:state_dict() must return a table of Tensors, got ' .. type(modelState), 2)
    end
    local optState: OptimizerState? = opt and opt:state_dict() or nil
    local schedState: SchedulerState? = sched and sched:state_dict() or nil
    if copy then
        modelState = snapshot(modelState, {}) :: StateDict
        if optState ~= nil then optState = snapshot(optState, {}) :: OptimizerState end
        if schedState ~= nil then schedState = snapshot(schedState, {}) :: SchedulerState end
    end
    return {
        format = Checkpoint.FORMAT,
        model = modelState,
        opt = optState,
        sched = schedState,
        config = modelConfig(model),
        copied = copy,
    }
end

function Checkpoint.load(
    model: Types.CheckpointModel,
    opt: OptimizerLike?,
    sched: SchedulerLike?,
    state: CheckpointState | StateValue,
    strict: boolean?
): CheckpointHandles
    assert(model ~= nil, 'checkpoint.load needs a model')
    assert(type(model) == 'table' and type(model.load_state_dict) == 'function', 'checkpoint.load needs a model with :load_state_dict(), got ' .. type(model))
    assert(type(state) == 'table', 'checkpoint.load needs a saved state table')
    if strict ~= nil then
        assert(type(strict) == 'boolean', 'checkpoint.load: strict must be a boolean, got ' .. type(strict))
    end
    local saved = state :: CheckpointState
    assert(
        saved.format == Checkpoint.FORMAT,
        string.format(
            'checkpoint format %s is not supported (this build writes and reads format %d)',
            tostring(saved.format),
            Checkpoint.FORMAT
        )
    )
    -- Task 518: refuse a checkpoint from a different architecture before any weight is copied.
    local wantConfig = saved.config
    local gotConfig = modelConfig(model)
    if wantConfig ~= nil and gotConfig ~= nil then
        for _, field in ipairs(CONFIG_FIELDS) do
            assert(
                wantConfig[field] == gotConfig[field],
                string.format(
                    'checkpoint was saved from a different model: saved [%s] vs target [%s]',
                    describeConfig(wantConfig),
                    describeConfig(gotConfig)
                )
            )
        end
    end
    assert(type(saved.model) == 'table', 'checkpoint.load: saved state model must be a table of Tensors, got ' .. tostring(saved.model))
    if saved.opt ~= nil and type(saved.opt) ~= 'table' then
        error('checkpoint.load: saved opt state must be a table, got ' .. type(saved.opt), 2)
    end
    if saved.sched ~= nil and type(saved.sched) ~= 'table' then
        error('checkpoint.load: saved sched state must be a table, got ' .. type(saved.sched), 2)
    end
    if opt ~= nil and type(opt) ~= 'table' then
        error('checkpoint.load: opt must be an optimizer or nil, got ' .. type(opt), 2)
    end
    if sched ~= nil and type(sched) ~= 'table' then
        error('checkpoint.load: sched must be a scheduler or nil, got ' .. type(sched), 2)
    end
    model:load_state_dict(saved.model, strict)
    local savedOpt = saved.opt
    if opt ~= nil and savedOpt ~= nil then
        opt:load_state_dict(savedOpt)
    end
    local savedSched = saved.sched
    if sched ~= nil and savedSched ~= nil then
        if strict == true then
            -- Task 505: strict refuses a scheduler snapshot that disagrees with the optimizer's lr.
            local tagged: SchedulerState = table.clone(savedSched) :: SchedulerState
            tagged.strict = true
            sched:load_state_dict(tagged)
        else
            sched:load_state_dict(savedSched)
        end
    end
    -- Task 522: hand back every handle that was restored, so a caller does not have to keep its own copies.
    return { model = model, opt = opt, sched = sched }
end

-- Task 521: a checkpoint was a Lua table, so it could not leave the session. encode/decode turn it into a string and
-- back. Tensors travel as flat float32 values with an explicit shape; anything that is not float32 is refused rather
-- than silently truncated. Cost is linear in parameters (measured: 30.9 ms to snapshot 3.45M parameters versus 0.110 ms
-- to alias them - tasks 520/523), so encode is for persistence, not for every step.
local TensorMod = require(script.Parent.Core.Tensor.Tensor)
local Root = require(script.Parent:FindFirstChild('init'))

local function sortedKeys(t: {[StateValue]: StateValue}): {StateValue}
    local keys: {StateValue} = {}
    for k in pairs(t) do
        keys[#keys + 1] = k
    end
    table.sort(keys, function(a: StateValue, b: StateValue): boolean
        local ta, tb = type(a), type(b)
        if ta == tb then
            if ta == 'number' then
                return (a :: number) < (b :: number)
            elseif ta == 'string' then
                return (a :: string) < (b :: string)
            end
            return tostring(a) < tostring(b)
        end
        return ta < tb
    end)
    return keys
end

-- Task 531: the text encoder used to call `get` and `string.format` once per weight (3.45M times for a 13.18 MB
-- model, 17.9 s). Values are read as raw float32 from the storage span and formatted in batches instead.
-- Task 547: `%.9g` renders inf/nan as the words `inf` and `nan`, which `tonumber` does not parse, so a model holding a
-- non-finite weight used to decode to something that was not what was written. Non-finite values now get their own tags,
-- which round-trip exactly on both codecs instead of being refused or silently mangled.
local function numberToken(v: number): string
    -- The trailing comma is part of the contract: tensor payloads are a comma-separated stream, so every token carries
    -- its own separator or the next token is glued onto it (the bug this had first).
    if v ~= v then
        return 'N,'
    elseif v == math.huge then
        return 'I,'
    elseif v == -math.huge then
        return 'K,'
    end
    return string.format('%.9g', v) .. ','
end

local FORMAT_CHUNK = 32
local FORMAT_PATTERN = '%.9g,' .. string.rep('%.9g,', FORMAT_CHUNK - 1)

local function isContiguous(t: Tensor): boolean
    local acc = 1
    for d = #t.shape, 1, -1 do
        if t.shape[d] > 1 and t.strides[d] ~= acc then
            return false
        end
        acc *= t.shape[d]
    end
    return true
end

local function readF32Bytes(t: Tensor): string
    if tostring(t.dtype) ~= 'LewaTorch.DType.Float32' then
        error('checkpoint: only float32 tensors are supported, got ' .. tostring(t.dtype))
    end
    local bytes = t.numel * 4
    if bytes == 0 then
        return ''
    end
    local sp = t._storageHandle.storage:GetSpans(t.offset, bytes)
    local pieces = table.create(#sp)
    for i = 1, #sp do
        pieces[i] = buffer.readstring(sp[i].buffer, sp[i].offset, sp[i].length)
    end
    return table.concat(pieces)
end

local function encodeFloatValues(t: Tensor, out: { string }): ()
    local total = t.numel
    if total > 0 and tostring(t.dtype) == 'LewaTorch.DType.Float32' and isContiguous(t) then
        local buf = buffer.fromstring(readF32Bytes(t))
        local chunk: {number} = table.create(FORMAT_CHUNK)
        local idx = 1
        while idx + FORMAT_CHUNK - 1 <= total do
            local finite = true
            for k = 1, FORMAT_CHUNK do
                local value = buffer.readf32(buf, (idx + k - 2) * 4)
                chunk[k] = value
                if value ~= value or value == math.huge or value == -math.huge then
                    finite = false
                end
            end
            if finite then
                out[#out + 1] = string.format(FORMAT_PATTERN, table.unpack(chunk, 1, FORMAT_CHUNK))
            else
                for k = 1, FORMAT_CHUNK do
                    out[#out + 1] = numberToken(chunk[k])
                end
            end
            idx += FORMAT_CHUNK
        end
        while idx <= total do
            out[#out + 1] = numberToken(buffer.readf32(buf, (idx - 1) * 4))
            idx += 1
        end
        return
    end
    local flat = t:reshape({ total })
    for i = 1, total do
        out[#out + 1] = numberToken(flat:get({ i }))
    end
end

local function encodeValue(v: StateValue, out: { string })
    local tv = type(v)
    if tv == 'number' then
        local n = v :: number
        if n ~= n then
            out[#out + 1] = 'N'
        elseif n == math.huge then
            out[#out + 1] = 'I'
        elseif n == -math.huge then
            out[#out + 1] = 'K'
        else
            out[#out + 1] = 'n' .. string.format('%.17g', n) .. ';'
        end
    elseif tv == 'string' then
        local s = v :: string
        out[#out + 1] = 's' .. #s .. ':' .. s
    elseif tv == 'boolean' then
        out[#out + 1] = (v :: boolean) and 'T' or 'F'
    elseif tv == 'table' then
        local t = v :: Tensor
        if TensorMod.is_tensor(t) then
            if tostring(t.dtype) ~= 'LewaTorch.DType.Float32' then
                error('checkpoint.encode: only float32 tensors are supported, got ' .. tostring(t.dtype))
            end
            out[#out + 1] = 'X' .. #t.shape .. ':'
            for i = 1, #t.shape do
                out[#out + 1] = t.shape[i] .. ','
            end
            out[#out + 1] = '|' .. t.numel .. ':'
            encodeFloatValues(t, out)
        else
            local entries = v :: {[StateValue]: StateValue}
            local keys = sortedKeys(entries)
            out[#out + 1] = 'D' .. #keys .. '{'
            for _, k in ipairs(keys) do
                encodeValue(k, out)
                encodeValue(entries[k], out)
            end
            out[#out + 1] = '}'
        end
    else
        error('checkpoint.encode: cannot encode a ' .. tv)
    end
end

-- Task 537: `copied` records HOW a state was produced (live alias vs snapshot), not what it holds, so it is not part
-- of the encoded form. The argument is byte equality, not taste: a snapshot and an alias of the same weights must
-- produce the same checkpoint, and before this they differed in that one field. `save` still returns the flag.
-- Task 541: the strip is TOP LEVEL ONLY, and that is the documented contract. `copied` is a field of the table `save`
-- returns, so that is the only place it can mean provenance; a caller who nests a saved state inside another table is
-- describing their own structure and keeps it. Recursing would cost a full structural walk on every encode to chase a
-- field that cannot appear at depth without the caller putting it there.
local function forEncoding(state: StateValue): {[StateValue]: StateValue}
    local entries = state :: {[StateValue]: StateValue}
    local out: {[StateValue]: StateValue} = {}
    for k, v in pairs(entries) do
        if k ~= 'copied' then
            out[k] = v
        end
    end
    return out
end

function Checkpoint.encode(state: StateValue): string
    assert(type(state) == 'table', 'checkpoint.encode needs a state table')
    local out = {}
    encodeValue(forEncoding(state), out)
    return table.concat(out)
end

local function parseNumber(text: string, label: string): number
    local n = tonumber(text)
    if n == nil then
        error('checkpoint.decode: invalid ' .. label .. ' ' .. tostring(text))
    end
    return n
end

local function decodeValue(s: string, pos: { number }): StateValue
    local i = pos[1]
    local tag = string.sub(s, i, i)
    if tag == 'N' then
        pos[1] = i + 1
        return 0 / 0
    elseif tag == 'I' then
        pos[1] = i + 1
        return math.huge
    elseif tag == 'K' then
        pos[1] = i + 1
        return -math.huge
    elseif tag == 'n' then
        local stop = string.find(s, ';', i + 1, true)
        assert(stop, 'checkpoint.decode: unterminated number at ' .. tostring(i))
        pos[1] = stop + 1
        return parseNumber(string.sub(s, i + 1, stop - 1), 'number')
    elseif tag == 's' then
        local colon = string.find(s, ':', i + 1, true)
        assert(colon, 'checkpoint.decode: unterminated string header')
        local len = parseNumber(string.sub(s, i + 1, colon - 1), 'string length')
        if len < 0 or len ~= math.floor(len) then
            error('checkpoint.decode: string length must be a non-negative integer, got ' .. tostring(len))
        end
        if colon + len > #s then
            error(string.format('checkpoint.decode: truncated string at offset %d: header says %d byte(s), only %d remain', colon + 1, len, #s - colon))
        end
        local value = string.sub(s, colon + 1, colon + len)
        pos[1] = colon + len + 1
        return value
    elseif tag == 'T' then
        pos[1] = i + 1
        return true
    elseif tag == 'F' then
        pos[1] = i + 1
        return false
    elseif tag == 'X' then
        local colon = string.find(s, ':', i + 1, true)
        assert(colon, 'checkpoint.decode: unterminated tensor header')
        local rank = parseNumber(string.sub(s, i + 1, colon - 1), 'tensor rank')
        if rank < 0 or rank ~= math.floor(rank) then
            error('checkpoint.decode: tensor rank must be a non-negative integer, got ' .. tostring(rank))
        end
        local shape: Types.Shape = {}
        local p = colon + 1
        for d = 1, rank do
            local comma = string.find(s, ',', p, true)
            assert(comma, 'checkpoint.decode: unterminated tensor shape')
            local dim = parseNumber(string.sub(s, p, comma - 1), 'tensor dimension')
            if dim < 0 or dim ~= math.floor(dim) then
                error('checkpoint.decode: tensor dimension must be a non-negative integer, got ' .. tostring(dim))
            end
            shape[d] = dim
            p = comma + 1
        end
        local c2 = string.find(s, ':', p + 1, true)
        assert(c2, 'checkpoint.decode: unterminated tensor numel')
        local numel = parseNumber(string.sub(s, p + 1, c2 - 1), 'tensor numel')
        if numel < 0 or numel ~= math.floor(numel) then
            error('checkpoint.decode: tensor numel must be a non-negative integer, got ' .. tostring(numel))
        end
        -- Task 549: the shape must multiply to the declared numel. A header claiming {2,2} with numel 1 used to allocate a
        -- 2x2 tensor and read one value into it, which is a direct route to aliased or uninitialised weights.
        local product = 1
        for d = 1, rank do
            product *= shape[d]
        end
        if product ~= numel then
            error(
                string.format(
                    'checkpoint.decode: tensor shape [%s] needs %d values but the payload claims %d',
                    table.concat(shape, 'x'),
                    product,
                    numel
                )
            )
        end
        local values: {number} = {}
        local q = c2 + 1
        for e = 1, numel do
            local comma = string.find(s, ',', q, true)
            assert(comma, 'checkpoint.decode: unterminated tensor payload')
            local token = string.sub(s, q, comma - 1)
            if token == 'N' then
                values[e] = 0 / 0
            elseif token == 'I' then
                values[e] = math.huge
            elseif token == 'K' then
                values[e] = -math.huge
            else
                values[e] = parseNumber(token, 'tensor value')
            end
            q = comma + 1
        end
        pos[1] = q
        local t = Root.tensor(values)
        return t:reshape(shape)
    elseif tag == 'D' then
        local brace = string.find(s, '{', i + 1, true)
        assert(brace, 'checkpoint.decode: unterminated table')
        pos[1] = brace + 1
        local out: {[StateValue]: StateValue} = {}
        while string.sub(s, pos[1], pos[1]) ~= '}' do
            local k = decodeValue(s, pos)
            out[k] = decodeValue(s, pos)
        end
        pos[1] = pos[1] + 1
        return out
    end
    error('checkpoint.decode: unexpected byte at ' .. tostring(i) .. ' (' .. tostring(tag) .. ')')
end

function Checkpoint.decode(text: string): StateValue
    assert(type(text) == 'string', 'checkpoint.decode needs a string')
    local pos = { 1 }
    local value = decodeValue(text, pos)
    -- Task 530: a decode used to stop as soon as the first value was complete, so a padded or appended checkpoint
    -- decoded "successfully" and silently ignored whatever followed. Trailing bytes are corruption, not padding.
    if pos[1] <= #text then
        error(
            string.format(
                'checkpoint.decode: %d trailing byte(s) start at offset %d of %d (expected exactly one value)',
                #text - pos[1] + 1,
                pos[1],
                #text
            )
        )
    end
    return value
end
-- Task 529: the text codec costs 3.61 bytes per float and 17.9 s for a 13.18 MB model (task 524). The binary form keeps
-- the same envelope but moves tensor values as raw float32 bytes: `B1:<headerLen>:<header><payload>`, where the header is
-- the ordinary text encoding of the state with every tensor replaced by `{ __bin = <byte offset>, numel, shape }`. The
-- offset travels WITH the marker, so the rebuild does not depend on table traversal order.
local function blitTensor(t: Tensor, src: buffer, srcOffset: number): ()
    local bytes = t.numel * 4
    if bytes == 0 then
        return
    end
    local sp = t._storageHandle.storage:GetSpans(t.offset, bytes)
    local done = 0
    for i = 1, #sp do
        buffer.copy(sp[i].buffer, sp[i].offset, src, srcOffset + done, sp[i].length)
        done += sp[i].length
    end
end

type PlannedBlit = { node: Tensor, offset: number, bytes: number }

function Checkpoint.encodeBinary(state: StateValue): string
    assert(type(state) == 'table', 'checkpoint.encodeBinary needs a state table')
    local planned: {PlannedBlit} = {}
    local total = 0
    local function walk(node: StateValue): StateValue
        if type(node) ~= 'table' then
            return node
        end
        local t = node :: Tensor
        if TensorMod.is_tensor(t) then
            if tostring(t.dtype) ~= 'LewaTorch.DType.Float32' then
                error('checkpoint.encodeBinary: only float32 tensors are supported, got ' .. tostring(t.dtype))
            end
            local bytes = t.numel * 4
            local marker: StateValue = { __bin = total, numel = t.numel, shape = table.clone(t.shape) }
            planned[#planned + 1] = { node = t, offset = total, bytes = bytes }
            total += bytes
            return marker
        end
        -- Task 556: `__bin` is this codec's marker key. A caller state that happens to carry it would be silently rebuilt
        -- from the payload on decode - the same aliasing route task 549 closed - so refuse it here, where the collision is
        -- still visible. (The text codec has no markers, so it is unaffected.)
        local entries = node :: {[StateValue]: StateValue}
        if entries.__bin ~= nil then
            error(
                'checkpoint.encodeBinary: __bin is reserved for tensor markers and cannot appear in a state table (rename the field)'
            )
        end
        local out: {[StateValue]: StateValue} = {}
        -- Task 533: walk in sorted key order, exactly as the text codec does. With `pairs` the header followed hash
        -- order, so two structurally equal states built in different orders produced different bytes (measured: a model
        -- saved twice did not encode identically). Deterministic bytes are what make a checkpoint comparable and
        -- content-addressable.
        for _, k in ipairs(sortedKeys(entries)) do
            out[k] = walk(entries[k])
        end
        return out
    end
    local header = Checkpoint.encode(walk(state))
    -- Task 533: one pre-sized buffer, filled span by span. Task 539: the header is written into that SAME buffer, so the
    -- payload is never materialised as its own string and then copied again by the concatenation - 14 MB is copied once.
    local prefix = 'B1:' .. #header .. ':'
    local payloadStart = #prefix + #header
    local out = buffer.create(payloadStart + total)
    local headBuf = buffer.fromstring(prefix .. header)
    buffer.copy(out, 0, headBuf, 0, payloadStart)
    for i = 1, #planned do
        local entry = planned[i]
        local t, offset, bytes = entry.node, entry.offset, entry.bytes
        if bytes > 0 then
            local sp = t._storageHandle.storage:GetSpans(t.offset, bytes)
            local done = 0
            for s = 1, #sp do
                buffer.copy(out, payloadStart + offset + done, sp[s].buffer, sp[s].offset, sp[s].length)
                done += sp[s].length
            end
            -- Task 548: encoding is two passes - plan the offsets, then copy. That is only safe while a tensor still
            -- holds the byte count it had when it was planned, so check it instead of assuming it.
            if done ~= bytes then
                error(
                    string.format(
                        'checkpoint.encodeBinary: a tensor changed during encoding (planned %d bytes, storage now yields %d)',
                        bytes,
                        done
                    )
                )
            end
        end
    end
    return buffer.tostring(out)
end

-- Task 536: `saveBinary` is save + encode without the snapshot round trip. The encoder reads the weights directly, so
-- the default copy would be written once and read immediately after. Pass `{ copy = true }` for snapshot semantics.
-- Task 545: decode + load in one call, so a caller cannot persist a checkpoint and then forget the decode step.
function Checkpoint.loadBinary(
    blob: string,
    model: Types.CheckpointModel,
    opt: OptimizerLike?,
    sched: SchedulerLike?,
    strict: boolean?
): CheckpointHandles
    return Checkpoint.load(model, opt, sched, Checkpoint.decodeBinary(blob), strict)
end

function Checkpoint.saveBinary(model: Types.CheckpointModel, opt: OptimizerLike?, sched: SchedulerLike?, opts: CheckpointOptions?): string
    if opts ~= nil then
        assert(type(opts) == 'table', 'checkpoint.saveBinary: opts must be a table, got ' .. type(opts))
        if opts.copy ~= nil then
            assert(type(opts.copy) == 'boolean', 'checkpoint.saveBinary: opts.copy must be a boolean, got ' .. type(opts.copy))
        end
    end
    local o: CheckpointOptions = opts or {}
    return Checkpoint.encodeBinary(Checkpoint.save(model, opt, sched, { copy = o.copy == true }))
end

function Checkpoint.decodeBinary(blob: string): StateValue
    assert(type(blob) == 'string', 'checkpoint.decodeBinary needs a string')
    assert(
        string.sub(blob, 1, 3) == 'B1:',
        'checkpoint.decodeBinary: not a binary checkpoint (no B1: header)'
    )
    local colon = string.find(blob, ':', 4, true)
    assert(colon, 'checkpoint.decodeBinary: truncated header length')
    local headerLen = tonumber(string.sub(blob, 4, colon - 1))
    assert(headerLen and headerLen >= 0, 'checkpoint.decodeBinary: bad header length')
    local headerEnd = colon + headerLen
    assert(
        headerEnd <= #blob,
        string.format(
            'checkpoint.decodeBinary: header runs past the end (%d bytes wanted, %d available)',
            headerLen,
            #blob - colon
        )
    )
    -- Task 534: a corrupted length can land mid-value, where the text decoder's message ("unexpected byte at 137")
    -- points at the payload rather than at the thing that is actually wrong. Name the header.
    local okHeader, structure = pcall(Checkpoint.decode, string.sub(blob, colon + 1, headerEnd))
    if not okHeader then
        error(
            string.format(
                'checkpoint.decodeBinary: header of %d byte(s) at offset %d does not decode (%s)',
                headerLen,
                colon + 1,
                tostring(structure)
            )
        )
    end
    local payloadBytes = #blob - headerEnd
    local payload = buffer.fromstring(string.sub(blob, headerEnd + 1))
    type MarkerRange = { offset: number, bytes: number }
    local markers: {MarkerRange} = {}
    local function rebuild(node: StateValue): StateValue
        if type(node) ~= 'table' then
            return node
        end
        local entries = node :: {[StateValue]: StateValue}
        if entries.__bin ~= nil then
            -- Task 549: same check on the binary side, for the same reason.
            local marker = entries :: {__bin: number, numel: number, shape: {number}}
            local shape = marker.shape
            local numel = marker.numel
            local product = 1
            for d = 1, #shape do
                product *= shape[d]
            end
            if product ~= numel then
                error(
                    string.format(
                        'checkpoint.decodeBinary: tensor shape [%s] needs %d values but the marker claims %d',
                        table.concat(shape, 'x'),
                        product,
                        numel
                    )
                )
            end
            local bytes = numel * 4
            local binOffset = marker.__bin
            -- Task 563: an offset below zero used to slip past the upper-bound check and
            -- fail inside buffer access; refuse it by name so the tiling rule covers negatives.
            if binOffset < 0 then
                error(
                    string.format(
                        'checkpoint.decodeBinary: tensor __bin offset %d is negative',
                        binOffset
                    )
                )
            end
            assert(
                binOffset + bytes <= payloadBytes,
                string.format(
                    'checkpoint.decodeBinary: tensor at byte %d needs %d bytes but the payload has %d',
                    binOffset,
                    bytes,
                    payloadBytes
                )
            )
            local t = TensorMod.new(shape)
            blitTensor(t, payload, binOffset)
            markers[#markers + 1] = { offset = binOffset, bytes = bytes }
            return t
        end
        local out: {[StateValue]: StateValue} = {}
        for k, v in pairs(entries) do
            out[k] = rebuild(v)
        end
        return out
    end
    local state = rebuild(structure)
    -- Task 543: the markers must TILE the payload - sorted by offset, each starting exactly where the previous ended.
    -- Summing them alone accepted overlapping markers, which decoded "successfully" into aliased garbage; that is the
    -- worst failure in this family, because the load succeeds and the weights are silently wrong.
    table.sort(markers, function(a: MarkerRange, b: MarkerRange): boolean
        return a.offset < b.offset
    end)
    local running = 0
    for i = 1, #markers do
        local offset, bytes = markers[i].offset, markers[i].bytes
        if bytes == 0 then
            -- Task 542: an empty tensor occupies no payload, so it cannot overlap or leave a gap; several of them may
            -- share an offset, and sort order among them is arbitrary. The only thing worth checking is that the offset
            -- is inside the payload at all.
            if offset < 0 or offset > payloadBytes then
                error(
                    string.format(
                        'checkpoint.decodeBinary: marker %d (empty) claims byte %d outside the %d-byte payload',
                        i,
                        offset,
                        payloadBytes
                    )
                )
            end
        else
            if offset ~= running then
                error(
                    string.format(
                        'checkpoint.decodeBinary: marker %d starts at byte %d but the payload is filled up to %d (%s)',
                        i,
                        offset,
                        running,
                        if offset < running then 'overlap' else 'gap'
                    )
                )
            end
            running += bytes
        end
    end
    -- Task 538: the payload length used to be "whatever is left", so bytes appended to a valid blob were accepted
    -- silently - the same defect 530 fixed for the text path, and the one a corrupted file on disk would hit.
    if running ~= payloadBytes then
        error(
            string.format(
                'checkpoint.decodeBinary: %d trailing byte(s) of payload start at offset %d (markers claim %d)',
                payloadBytes - running,
                headerEnd + running + 1,
                running
            )
        )
    end
    return state
end

return Checkpoint