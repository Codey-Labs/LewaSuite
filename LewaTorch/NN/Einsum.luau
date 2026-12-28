--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- NN.Einsum  `einsum(equation, ...)` as sugar over existing ops.
--
-- Supported: explicit ("ij,jk->ik") and implicit ("ij,jk") equations, letters
-- a-zA-Z as labels, repeated labels inside one term (a diagonal, e.g.
-- "ii->i"), ellipsis ("...ij,...jk->...ik", broadcast across operands), and an
-- optional trailing options table `{ optimize = true }` (task 196) that picks a
-- greedy pairwise contraction order for 3+ operands instead of materialising the
-- full label-union broadcast tensor. Invalid labels, repeated output labels,
-- output labels absent from the inputs, mismatched non-ellipsis sizes, scalar
-- (empty) outputs and unknown options are rejected.
--
-- Dispatch, in order:
--   1. `optimize = true` with 3+ operands: contract the pair with the smallest
--      intermediate (result labels needed later or in the output) first, using
--      the two-operand path recursively.
--   2. Two operands forming a single shared summed group lower to ONE matmul
--      (no batch labels) or ONE bmm (with batch labels), after permute+reshape.
--   3. Everything else uses the broadcast form: align each operand to the union
--      of labels via permute/unsqueeze/expand, multiply, sum the reduced axes,
--      then permute into the output order.
--   4. Repeated labels are extracted to a diagonal first, per element (the only
--      case that cannot be expressed as a reshape).
--
-- Every step is built from registered, differentiable Tensor ops, so gradients
-- flow through einsum automatically and nothing here touches the graph builder.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
export type EinsumOptions = { optimize: boolean? }
export type EinsumArg = Tensor | EinsumOptions
local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)

local Einsum = {}

local LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"

local function isLetter(ch: string): boolean
	return string.find(LETTERS, ch, 1, true) ~= nil
end

local function chars(s: string): { string }
	local out = table.create(#s)
	for i = 1, #s do out[i] = string.sub(s, i, i) end
	return out
end

local function positionOf(list: { string }, ch: string): number?
	for k, v in ipairs(list) do
		if v == ch then return k end
	end
	return nil
end

-- Extract the diagonal for repeated labels: "ii->i", "iji->ij", "iii->i".
-- Returns a rank-reduced tensor plus the term with each label kept once.
local function diagonalise(t: Tensor, term: string): (Tensor, string)
	local axes: { [string]: { number } } = {}
	local uniq: { string } = {}
	for i = 1, #term do
		local ch = string.sub(term, i, i)
		if axes[ch] == nil then
			axes[ch] = {}
			uniq[#uniq + 1] = ch
		end
		local list = axes[ch]
		list[#list + 1] = i
	end
	local shape: { number } = table.create(#uniq)
	for k, ch in ipairs(uniq) do
		local list = axes[ch]
		local d = t.shape[list[1]]
		for _, ax in ipairs(list) do
			if t.shape[ax] ~= d then
				error(string.format("einsum: repeated label '%s' has mismatched sizes (%d vs %d) in term '%s'", ch, d, t.shape[ax], term))
			end
		end
		shape[k] = d
	end
	local out: Tensor = TensorMod.new(shape)
	local nd = #shape
	local coord: { [string]: number } = {}
	local idxIn: { number } = table.create(#term)
	local idxOut: { number } = table.create(nd)
	local function rec(k: number)
		if k > nd then
			for i = 1, #term do
				idxIn[i] = coord[string.sub(term, i, i)]
			end
			out:set_(idxOut, t:get(idxIn))
			return
		end
		for v = 1, shape[k] do
			coord[uniq[k]] = v
			idxOut[k] = v
			rec(k + 1)
		end
	end
	if nd > 0 then rec(1) end
	return out, table.concat(uniq)
end

local function validatePart(part: string, where: string, equation: string)
	for k = 1, #part do
		local ch = string.sub(part, k, k)
		if ch == "." or not isLetter(ch) then
			error(string.format("einsum: bad subscript '%s' in %s of '%s'", ch, where, equation))
		end
	end
end

function Einsum.einsum(equation: string, ...: EinsumArg): Tensor
	local operands = table.pack(...)
	local n = operands.n
	assert(type(equation) == "string", "einsum: equation must be a string")
	local opts: EinsumOptions? = nil
	if n >= 2 and type(operands[n]) == "table" and operands[n].shape == nil then
		opts = operands[n] :: EinsumOptions
		n -= 1
	end
	local optsTable = opts :: EinsumOptions?
	if optsTable ~= nil then
		for key in pairs(optsTable) do
			if key ~= "optimize" then
				error("einsum: unknown option '" .. tostring(key) .. "'")
			end
		end
		if optsTable.optimize ~= nil and type(optsTable.optimize) ~= "boolean" then
			error("einsum: optimize must be a boolean")
		end
	end
	local optimize = optsTable ~= nil and optsTable.optimize == true
	assert(n >= 1, "einsum: needs at least one operand")
	local spec = string.gsub(equation, "%s", "")
	local arrow = string.find(spec, "->", 1, true)
	local lhs = if arrow then string.sub(spec, 1, arrow - 1) else spec
	local rhs = if arrow then string.sub(spec, arrow + 2) else nil
	local rawTerms: { string } = {}
	local start = 1
	while true do
		local comma = string.find(lhs, ",", start, true)
		if comma == nil then
			rawTerms[#rawTerms + 1] = string.sub(lhs, start)
			break
		end
		rawTerms[#rawTerms + 1] = string.sub(lhs, start, comma - 1)
		start = comma + 1
	end
	if #rawTerms ~= n then
		error(string.format("einsum: %d operand(s) but %d term(s) in '%s'", n, #rawTerms, equation))
	end
	-- Pass 1: split ellipses, validate characters and ranks, collect explicit labels.
	local tBefore: { string } = table.create(n)
	local tAfter: { string } = table.create(n)
	local tHas: { boolean } = table.create(n)
	local explicitSet: { [string]: boolean } = {}
	local maxEllipsis = 0
	for i = 1, #rawTerms do
		local raw = rawTerms[i]
		if #raw == 0 then
			error("einsum: empty term " .. i .. " in '" .. equation .. "'")
		end
		local pos = string.find(raw, "...", 1, true)
		local before, after, has = raw, "", false
		if pos ~= nil then
			if string.find(raw, "...", pos + 3, true) ~= nil then
				error("einsum: multiple ellipses in term " .. i .. " ('" .. raw .. "') of '" .. equation .. "'")
			end
			has = true
			before = string.sub(raw, 1, pos - 1)
			after = string.sub(raw, pos + 3)
		end
		validatePart(before, "term " .. i, equation)
		validatePart(after, "term " .. i, equation)
		for _, ch in ipairs(chars(before .. after)) do explicitSet[ch] = true end
		tBefore[i], tAfter[i], tHas[i] = before, after, has
		local op = operands[i] :: Tensor
		local explicitCount = #before + #after
		if has then
			local extra = op.ndim - explicitCount
			if extra < 0 then
				error(string.format("einsum: term %d ('%s') has %d explicit label(s) but operand %d has %d dim(s) in '%s'", i, raw, explicitCount, i, op.ndim, equation))
			end
			if extra > maxEllipsis then maxEllipsis = extra end
		elseif #raw ~= op.ndim then
			error(string.format("einsum: term %d ('%s') has %d label(s) but operand %d has %d dim(s) in '%s'", i, raw, #raw, i, op.ndim, equation))
		end
	end
	-- Output ellipsis and its explicit labels.
	local rhsHas = false
	local rhsBefore, rhsAfter = "", ""
	if rhs ~= nil then
		local pos = string.find(rhs, "...", 1, true)
		if pos ~= nil then
			if string.find(rhs, "...", pos + 3, true) ~= nil then
				error("einsum: multiple ellipses in output of '" .. equation .. "'")
			end
			rhsHas = true
			rhsBefore = string.sub(rhs, 1, pos - 1)
			rhsAfter = string.sub(rhs, pos + 3)
		else
			rhsBefore = rhs
		end
		validatePart(rhsBefore, "output", equation)
		validatePart(rhsAfter, "output", equation)
		for _, ch in ipairs(chars(rhsBefore .. rhsAfter)) do explicitSet[ch] = true end
		if rhsHas and maxEllipsis == 0 then
			error("einsum: output ellipsis but no input ellipsis in '" .. equation .. "'")
		end
	end
	-- Generate unused labels for the broadcast (ellipsis) dimensions, right-aligned per operand.
	local ellLabels: { string } = {}
	for k = 1, #LETTERS do
		if #ellLabels >= maxEllipsis then break end
		local ch = string.sub(LETTERS, k, k)
		if not explicitSet[ch] then ellLabels[#ellLabels + 1] = ch end
	end
	if #ellLabels < maxEllipsis then
		error("einsum: not enough unused letters for ellipsis in '" .. equation .. "'")
	end
	local ellByRank: { [number]: string } = {}
	for r = 1, maxEllipsis do
		local suffix: { string } = {}
		for k = maxEllipsis - r + 1, maxEllipsis do
			suffix[#suffix + 1] = ellLabels[k]
		end
		ellByRank[r] = table.concat(suffix)
	end
	local ellSet: { [string]: boolean } = {}
	for _, ch in ipairs(ellLabels) do ellSet[ch] = true end
	local terms: { string } = table.create(n)
	for i = 1, n do
		if tHas[i] then
			local op = operands[i] :: Tensor
			local extra = op.ndim - (#tBefore[i] + #tAfter[i])
			local mid = if extra > 0 then (ellByRank[extra] :: string) else ""
			terms[i] = tBefore[i] .. mid .. tAfter[i]
		else
			terms[i] = rawTerms[i]
		end
	end
	local outLabels: { string }
	if rhs ~= nil then
		local expandedRhs = if rhsHas then rhsBefore .. table.concat(ellLabels) .. rhsAfter else rhsBefore
		validatePart(expandedRhs, "output", equation)
		outLabels = chars(expandedRhs)
		local seenOut: { [string]: boolean } = {}
		for _, ch in ipairs(outLabels) do
			if seenOut[ch] then
				error("einsum: output label '" .. ch .. "' repeated in '" .. equation .. "'")
			end
			seenOut[ch] = true
		end
	else
		local counts: { [string]: number } = {}
		local order: { string } = {}
		for _, term in ipairs(terms) do
			for _, ch in ipairs(chars(term)) do
				if counts[ch] == nil then
					counts[ch] = 0
					order[#order + 1] = ch
				end
				counts[ch] += 1
			end
		end
		local implicit: { string } = {}
		for _, ch in ipairs(ellLabels) do implicit[#implicit + 1] = ch end
		local others: { string } = {}
		for _, ch in ipairs(order) do
			if counts[ch] == 1 and not ellSet[ch] then others[#others + 1] = ch end
		end
		table.sort(others)
		for _, ch in ipairs(others) do implicit[#implicit + 1] = ch end
		outLabels = implicit
	end
	if #outLabels == 0 then
		error("einsum: scalar output is not supported in '" .. equation .. "'")
	end
	-- diagonalise repeated labels, then validate sizes
	local work: { Tensor } = {}
	local wterms: { string } = {}
	for i = 1, #terms do
		local term = terms[i]
		local seenRep: { [string]: boolean } = {}
		local repeated = false
		for _, ch in ipairs(chars(term)) do
			if seenRep[ch] then repeated = true end
			seenRep[ch] = true
		end
		if repeated then
			local d, dt = diagonalise(operands[i], term)
			work[i] = d
			wterms[i] = dt
		else
			work[i] = operands[i]
			wterms[i] = term
		end
	end
	local meta: { [string]: number } = {}
	for i = 1, #wterms do
		local term = wterms[i]
		local t: Tensor = work[i]
		if #term ~= t.ndim then
			error("einsum: internal diagonal shape mismatch in term '" .. term .. "'")
		end
		for k = 1, #term do
			local ch = string.sub(term, k, k)
			local d = t.shape[k]
			local prev = meta[ch]
			if prev ~= nil and prev ~= d then
				if ellSet[ch] == true and (prev == 1 or d == 1) then
					if d > prev then meta[ch] = d end
				else
					error(string.format("einsum: label '%s' is size %d in term %d ('%s') but %d elsewhere in '%s'", ch, d, i, term, prev, equation))
				end
			else
				meta[ch] = d
			end
		end
	end
	-- Ellipsis dimensions broadcast: expand size-1 axes to the metadata size.
	for i = 1, #wterms do
		local term = wterms[i]
		local t: Tensor = work[i]
		local wanted: { number } = table.create(#term)
		local changed = false
		for k = 1, #term do
			local ch = string.sub(term, k, k)
			local d = meta[ch]
			wanted[k] = d
			if t.shape[k] ~= d then changed = true end
		end
		if changed then work[i] = t:expand(wanted) end
	end
	local outSet: { [string]: boolean } = {}
	for _, ch in ipairs(outLabels) do
		if meta[ch] == nil then
			error("einsum: output label '" .. ch .. "' does not appear in any input of '" .. equation .. "'")
		end
		outSet[ch] = true
	end
	local function prodOf(labels: { string }): number
		local v = 1
		for _, ch in ipairs(labels) do v *= meta[ch] end
		return v
	end
	-- 0. optimize: greedy pairwise contraction for 3+ operands (task 196)
	if optimize and #wterms >= 3 then
		local items: { { term: string, tensor: Tensor } } = {}
		for i = 1, #wterms do
			items[i] = { term = wterms[i], tensor = work[i] }
		end
		local okOpt = true
		while #items > 1 and okOpt do
			local bestI: number? = nil
			local bestJ: number? = nil
			local bestNeeded: { string } = {}
			local bestSize = math.huge
			local bestUnion = math.huge
			for i = 1, #items - 1 do
				local labels1 = chars(items[i].term)
				for j = i + 1, #items do
					local labels2 = chars(items[j].term)
					local unionSet: { [string]: boolean } = {}
					local unionList: { string } = {}
					for _, ch in ipairs(labels1) do
						if not unionSet[ch] then
							unionSet[ch] = true
							unionList[#unionList + 1] = ch
						end
					end
					for _, ch in ipairs(labels2) do
						if not unionSet[ch] then
							unionSet[ch] = true
							unionList[#unionList + 1] = ch
						end
					end
					local needed: { string } = {}
					for _, ch in ipairs(unionList) do
						local keep = outSet[ch] == true
						if not keep then
							for k = 1, #items do
								if k ~= i and k ~= j and string.find(items[k].term, ch, 1, true) ~= nil then
									keep = true
									break
								end
							end
						end
						if keep then needed[#needed + 1] = ch end
					end
					if #needed > 0 then
						local size = 1
						for _, ch in ipairs(needed) do size *= meta[ch] end
						local unionProd = 1
						for _, ch in ipairs(unionList) do unionProd *= meta[ch] end
						if size < bestSize or (size == bestSize and unionProd < bestUnion) then
							bestI, bestJ = i, j
							bestNeeded = needed
							bestSize, bestUnion = size, unionProd
						end
					end
				end
			end
			if bestI == nil or bestJ == nil then
				okOpt = false
			else
				local pi = bestI :: number
				local pj = bestJ :: number
				local resultTerm = table.concat(bestNeeded)
				local pairEq = items[pi].term .. "," .. items[pj].term .. "->" .. resultTerm
				local okPair, pairResult = pcall(Einsum.einsum, pairEq, items[pi].tensor, items[pj].tensor)
				if not okPair then
					okOpt = false
				else
					table.remove(items, pj)
					table.remove(items, pi)
					items[#items + 1] = { term = resultTerm, tensor = pairResult }
				end
			end
		end
		if okOpt and #items == 1 then
			local finalItem = items[1]
			local finalLabels = chars(finalItem.term)
			local perm: { number } = {}
			local identity = true
			if #finalLabels ~= #outLabels then okOpt = false end
			if okOpt then
				for idx, ch in ipairs(outLabels) do
					local pos = positionOf(finalLabels, ch)
					if pos == nil then
						okOpt = false
						break
					end
					perm[idx] = pos
					if pos ~= idx then identity = false end
				end
			end
			if okOpt then
				if identity then return finalItem.tensor end
				return finalItem.tensor:permute(perm):contiguous()
			end
		end
	end
	-- 1. single-group contraction over two operands -> matmul / bmm
	if #wterms == 2 then
		local t1, t2 = wterms[1], wterms[2]
		local o1: Tensor, o2: Tensor = work[1], work[2]
		local set1: { [string]: boolean } = {}
		local set2: { [string]: boolean } = {}
		for _, ch in ipairs(chars(t1)) do set1[ch] = true end
		for _, ch in ipairs(chars(t2)) do set2[ch] = true end
		local okPattern = true
		for _, ch in ipairs(chars(t1)) do
			if not outSet[ch] and not set2[ch] then okPattern = false end
		end
		for _, ch in ipairs(chars(t2)) do
			if not outSet[ch] and not set1[ch] then okPattern = false end
		end
		local batch, free1, free2, summed = {}, {}, {}, {}
		if okPattern then
			for _, ch in ipairs(outLabels) do
				if set1[ch] and set2[ch] then
					batch[#batch + 1] = ch
				elseif set1[ch] then
					free1[#free1 + 1] = ch
				else
					free2[#free2 + 1] = ch
				end
			end
			for _, ch in ipairs(chars(t1)) do
				if not outSet[ch] then summed[#summed + 1] = ch end
			end
		end
		local ready = okPattern and #batch + #free1 + #free2 == #outLabels and #summed > 0
		if ready then
			for _, ch in ipairs(summed) do
				if not set2[ch] then ready = false end
			end
		end
		if ready then
			local order1: { string } = {}
			local order2: { string } = {}
			for _, ch in ipairs(batch) do order1[#order1 + 1] = ch end
			for _, ch in ipairs(free1) do order1[#order1 + 1] = ch end
			for _, ch in ipairs(summed) do order1[#order1 + 1] = ch end
			for _, ch in ipairs(batch) do order2[#order2 + 1] = ch end
			for _, ch in ipairs(summed) do order2[#order2 + 1] = ch end
			for _, ch in ipairs(free2) do order2[#order2 + 1] = ch end
			local p1: { number } = {}
			local p2: { number } = {}
			for k, ch in ipairs(order1) do
				local pos = string.find(t1, ch, 1, true)
				if pos ~= nil then p1[k] = pos end
			end
			for k, ch in ipairs(order2) do
				local pos = string.find(t2, ch, 1, true)
				if pos ~= nil then p2[k] = pos end
			end
			if #p1 == #t1 and #p2 == #t2 then
				local Bn, Pn, Sn, Qn = prodOf(batch), prodOf(free1), prodOf(summed), prodOf(free2)
				local A = o1:permute(p1):contiguous()
				local Bt = o2:permute(p2):contiguous()
				local A3 = A:reshape({ Bn, Pn, Sn })
				local B3 = Bt:reshape({ Bn, Sn, Qn })
				local C
				if Bn == 1 then
					-- no batch labels: one plain 2-D matmul
					C = A3:reshape({ Pn, Sn }):matmul(B3:reshape({ Sn, Qn })):reshape({ 1, Pn, Qn })
				else
					-- Task 358: count the batched bmm dispatch so pins can prove the path ran.
					rawset(_G, "__lewaTorchEinsumBmm", (rawget(_G, "__lewaTorchEinsumBmm") or 0) + 1)
					C = A3:bmm(B3)
				end
				local shapeLabels: { string } = {}
				local outShape: { number } = {}
				for _, ch in ipairs(batch) do
					shapeLabels[#shapeLabels + 1] = ch
					outShape[#outShape + 1] = meta[ch]
				end
				for _, ch in ipairs(free1) do
					shapeLabels[#shapeLabels + 1] = ch
					outShape[#outShape + 1] = meta[ch]
				end
				for _, ch in ipairs(free2) do
					shapeLabels[#shapeLabels + 1] = ch
					outShape[#outShape + 1] = meta[ch]
				end
				local packed = C:reshape(outShape)
				if #shapeLabels == #outLabels then
					local final: { number } = {}
					local identity = true
					for i, ch in ipairs(outLabels) do
						local pos = positionOf(shapeLabels, ch)
						if pos ~= nil then
							final[i] = pos
							if pos ~= i then identity = false end
						else
							identity = false
						end
					end
					if identity then return packed end
					if #final == #outLabels then return packed:permute(final) end
				end
			end
		end
	end
	-- 2. broadcast form
	local union: { string } = {}
	local seenLabel: { [string]: boolean } = {}
	for _, term in ipairs(wterms) do
		for _, ch in ipairs(chars(term)) do
			if not seenLabel[ch] then
				seenLabel[ch] = true
				union[#union + 1] = ch
			end
		end
	end
	local unionShape: { number } = table.create(#union)
	for k, ch in ipairs(union) do unionShape[k] = meta[ch] end
	local acc: Tensor? = nil
	for i, term in ipairs(wterms) do
		local t: Tensor = work[i]
		local perm: { number } = {}
		for _, ch in ipairs(union) do
			local pos = string.find(term, ch, 1, true)
			if pos ~= nil then perm[#perm + 1] = pos end
		end
		local identity = true
		for k, p in ipairs(perm) do
			if p ~= k then identity = false end
		end
		local cur = if identity then t else t:permute(perm)
		-- Insert size-1 axes ASCENDING: with every axis before k already in
		-- place, k <= ndim + 1 always holds, whereas descending would ask for
		-- unsqueeze(4) on a 2-D tensor (e.g. "ij,jk,kl->il").
		for k = 1, #union do
			if string.find(term, union[k], 1, true) == nil then
				cur = cur:unsqueeze(k)
			end
		end
		cur = cur:expand(unionShape)
		acc = if acc == nil then cur else acc:mul(cur)
	end
	assert(acc ~= nil, "einsum: no operands")
	local total = acc :: Tensor
	for k = #union, 1, -1 do
		if not outSet[union[k]] then total = total:sum(k, true) end
	end
	local finalPerm: { number } = {}
	for _, ch in ipairs(outLabels) do
		local pos = positionOf(union, ch)
		assert(pos ~= nil, "einsum: internal union label missing")
		finalPerm[#finalPerm + 1] = pos :: number
	end
	local used: { [number]: boolean } = {}
	for _, k in ipairs(finalPerm) do used[k] = true end
	for k = 1, #union do
		if not used[k] then finalPerm[#finalPerm + 1] = k end
	end
	local res = total:permute(finalPerm)
	local outShape: { number } = table.create(#outLabels)
	for i, ch in ipairs(outLabels) do outShape[i] = meta[ch] end
	return res:contiguous():reshape(outShape)
end

return Einsum
