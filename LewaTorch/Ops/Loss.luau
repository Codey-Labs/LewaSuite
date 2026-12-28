--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Ops.Loss  sequence + CTC loss operations
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Operation = require(script.Parent.Parent.Execution.Operation)
local Enums = Types.Enums

Operation.Register({
    name = "ctc",
    differentiable = true,
    fusible = false,
    validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
        assert(#inputs == 4, "ctc needs log_probs, targets, input_lengths, target_lengths")
        local lp = inputs[1] :: Types.Tensor
        local tg = inputs[2] :: Types.Tensor
        local il = inputs[3] :: Types.Tensor
        local tl = inputs[4] :: Types.Tensor
        local function shapeText(t: Types.Tensor): string
            return "[" .. table.concat(t.shape, "x") .. "]"
        end
        assert(lp.ndim == 3, "ctc log_probs must be 3D [T,N,C], got " .. shapeText(lp))
        local T, N, C = lp.shape[1], lp.shape[2], lp.shape[3]
        assert(T >= 1 and N >= 1 and C >= 1, string.format(
            "ctc log_probs must have T>=1, N>=1, C>=1, got %s", shapeText(lp)))
        assert(tg.ndim == 2, "ctc targets must be 2D [N,S], got " .. shapeText(tg))
        assert(tg.shape[1] == N, string.format(
            "ctc targets must have N=%d row(s) to match log_probs %s, got %s",
            N, shapeText(lp), shapeText(tg)))
        local S = tg.shape[2]
        -- Task 174ep: lengths must be 1-D with N values. The old check compared numel only,
        -- so a [N,1] tensor passed and then failed on get({n}); name the tensor and the shapes.
        assert(il.ndim == 1 and il.shape[1] == N, string.format(
            "ctc input_lengths must be 1-D with N=%d value(s) for log_probs %s = [T,N,C], got %s",
            N, shapeText(lp), shapeText(il)))
        assert(tl.ndim == 1 and tl.shape[1] == N, string.format(
            "ctc target_lengths must be 1-D with N=%d value(s) for log_probs %s = [T,N,C], got %s",
            N, shapeText(lp), shapeText(tl)))
        local blank = ctx.blank or 1
        assert(type(blank) == "number" and blank == math.floor(blank) and blank >= 1 and blank <= C,
            string.format("ctc blank must be an integer class id in 1..%d, got %s", C, tostring(blank)))
        for n = 1, N do
            local Tn = il:get({ n })
            assert(type(Tn) == "number" and Tn == math.floor(Tn) and Tn >= 1 and Tn <= T, string.format(
                "ctc input_lengths[%d] must be an integer in 1..%d, got %s", n, T, tostring(Tn)))
            local Sn = tl:get({ n })
            assert(type(Sn) == "number" and Sn == math.floor(Sn) and Sn >= 0 and Sn <= S, string.format(
                "ctc target_lengths[%d] must be an integer in 0..%d (targets width), got %s", n, S, tostring(Sn)))
            for i = 1, Sn do
                local label = tg:get({ n, i })
                assert(type(label) == "number" and label == math.floor(label) and label >= 1 and label <= C,
                    string.format(
                        "ctc targets[%d,%d] must be an integer class id in 1..%d (blank is %d), got %s",
                        n, i, C, blank, tostring(label)))
            end
        end
    end,
    inferShape = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
        return {(inputs[1] :: Types.Tensor).shape[2]}
    end,
    inferDType = function(inputs: Types.OperationInputs): Types.DType
        return (inputs[1] :: Types.Tensor).dtype
    end,
    inferDevice = function(): Types.Device
        return Enums.Device.CPU
    end,
})
return {}