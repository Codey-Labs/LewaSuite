--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Linalg  torch.linalg-compatible dense linear algebra for Tensor
--
-- Dense 2-D routines run in plain Lua double arrays and return Tensors in
-- Float32 or Float64 (Float64 when the input is Float64). Matrices use
-- 1-based Lua tables internally; tensor dims use LewaTorch's 1-based dims.
--////////////////////////////////////////////////////////////////////
local C = require(script.Parent.ExtraCommon)
local Types = C.Types
type Tensor = Types.Tensor
type Row = {number}
type MatrixRows = {Row}
type DType = Types.DType
type DTypeSpec = Types.DTypeSpec
type DimArg = number | {number}
type NormOrder = number | string
type TensorDims = number | {number} | {{number}}
local Linalg = {}
local Enums = C.Enums

local function outDType(t: Tensor?): DType
    return if t ~= nil and t.dtype == Enums.DType.Float64 then Enums.DType.Float64 else Enums.DType.Float32
end

local function isMatrix(t: Tensor, name: string): Tensor
    C.check(t, name)
    assert(t.ndim == 2, name .. ": expected a 2-D matrix, got ndim " .. tostring(t.ndim))
    return t
end

local function toRows(t: Tensor, name: string): (MatrixRows, number, number)
    isMatrix(t, name)
    local m, n = t.shape[1], t.shape[2]
    local vals = C.flatTable(t)
    local rows = table.create(m)
    for i = 1, m do
        local row = table.create(n)
        local base = (i - 1) * n
        for j = 1, n do row[j] = vals[base + j] end
        rows[i] = row
    end
    return rows, m, n
end

local function fromRows(rows: MatrixRows, m: number, n: number, dtype: DTypeSpec?): Tensor
    local vals = table.create(m * n)
    local k = 0
    for i = 1, m do
        for j = 1, n do
            k += 1
            vals[k] = rows[i][j]
        end
    end
    return C.fromFlat({ m, n }, vals, dtype or Enums.DType.Float32)
end

local function vectorFrom(vals: {number}, dtype: DTypeSpec?): Tensor
    return C.fromFlat({ #vals }, vals, dtype or Enums.DType.Float32)
end

local function zerosRows(m: number, n: number): (MatrixRows, number, number)
    local rows = table.create(m)
    for i = 1, m do rows[i] = table.create(n, 0) end
    return rows, m, n
end

local function identityRows(n: number): (MatrixRows, number, number)
    local rows, _, _ = zerosRows(n, n)
    for i = 1, n do rows[i][i] = 1 end
    return rows, n, n
end

local function copyRows(A: MatrixRows, m: number, n: number): (MatrixRows, number, number)
    local out = table.create(m)
    for i = 1, m do out[i] = table.clone(A[i]) end
    return out, m, n
end

local function transposeRows(A: MatrixRows, m: number, n: number): (MatrixRows, number, number)
    local out = table.create(n)
    for j = 1, n do
        local row = table.create(m)
        for i = 1, m do row[i] = A[i][j] end
        out[j] = row
    end
    return out, n, m
end

local function matmulRows(A: MatrixRows, B: MatrixRows, m: number, k: number, n: number): (MatrixRows, number, number)
    local out = table.create(m)
    for i = 1, m do
        local row = table.create(n, 0)
        local ai = A[i]
        for p = 1, k do
            local a = ai[p]
            if a ~= 0 then
                local bp = B[p]
                for j = 1, n do row[j] += a * bp[j] end
            end
        end
        out[i] = row
    end
    return out, m, n
end

local function dotRows(a: Row, b: Row, n: number): number
    local s = 0
    for i = 1, n do s += a[i] * b[i] end
    return s
end

local function copyVector(v: Row, n: number): {number}
    local out = table.create(n)
    for i = 1, n do out[i] = v[i] end
    return out
end

-- Gaussian elimination with partial pivoting. A is n x n, B is n x k.
-- Returns X rows (n x k) or nil when singular.
local function gaussSolve(Ain: MatrixRows, n: number, Bin: MatrixRows, k: number, singularTol: number?): MatrixRows?
    local A, _, _ = copyRows(Ain, n, n)
    local B = table.create(n)
    for i = 1, n do B[i] = table.clone(Bin[i]) end
    local tol = singularTol or 1e-12
    for col = 1, n do
        local piv, best = col, math.abs(A[col][col])
        for r = col + 1, n do
            local v = math.abs(A[r][col])
            if v > best then best = v; piv = r end
        end
        if best <= tol then return nil end
        if piv ~= col then
            A[col], A[piv] = A[piv], A[col]
            B[col], B[piv] = B[piv], B[col]
        end
        local diag = A[col][col]
        for r = col + 1, n do
            local factor = A[r][col] / diag
            if factor ~= 0 then
                A[r][col] = 0
                local ar, ac = A[r], A[col]
                for j = col + 1, n do ar[j] -= factor * ac[j] end
                local br, bc = B[r], B[col]
                for j = 1, k do br[j] -= factor * bc[j] end
            end
        end
    end
    -- back substitution
    local X = table.create(n)
    for i = 1, n do X[i] = table.create(k, 0) end
    for i = n, 1, -1 do
        local aii = A[i][i]
        for c = 1, k do
            local s = B[i][c]
            for j = i + 1, n do s -= A[i][j] * X[j][c] end
            X[i][c] = s / aii
        end
    end
    return X
end

local function determinantRows(A: MatrixRows, n: number): (number, number)
    local M, _, _ = copyRows(A, n, n)
    local sign = 1
    local det = 1
    for col = 1, n do
        local piv, best = col, math.abs(M[col][col])
        for r = col + 1, n do
            local v = math.abs(M[r][col])
            if v > best then best = v; piv = r end
        end
        if best == 0 then return 0, 0 end
        if piv ~= col then
            M[col], M[piv] = M[piv], M[col]
            sign = -sign
        end
        local diag = M[col][col]
        det *= diag
        for r = col + 1, n do
            local factor = M[r][col] / diag
            if factor ~= 0 then
                M[r][col] = 0
                for j = col + 1, n do M[r][j] -= factor * M[col][j] end
            end
        end
    end
    return sign * det, sign
end

-- LU with partial pivoting: P_std * A = L * U. pivots[k] is the row swapped with k.
local function luRows(Ain: MatrixRows, n: number): (MatrixRows, {number})
    local LU, _, _ = copyRows(Ain, n, n)
    local pivots = table.create(n)
    for i = 1, n do pivots[i] = i end
    for k = 1, n do
        local p, best = k, math.abs(LU[k][k])
        for r = k + 1, n do
            local v = math.abs(LU[r][k])
            if v > best then best = v; p = r end
        end
        if p ~= k then
            LU[k], LU[p] = LU[p], LU[k]
        end
        pivots[k] = p
        local piv = LU[k][k]
        if piv == 0 then
            -- singular; leave zeros below
        else
            for r = k + 1, n do
                local factor = LU[r][k] / piv
                LU[r][k] = factor
                if factor ~= 0 then
                    for j = k + 1, n do LU[r][j] -= factor * LU[k][j] end
                end
            end
        end
    end
    return LU, pivots
end

local function luSolveRows(LU: MatrixRows, pivots: {number}, Bin: MatrixRows, n: number, k: number): (MatrixRows, number, number)
    local B = table.create(n)
    for i = 1, n do B[i] = table.clone(Bin[i]) end
    for i = 1, n do
        local p = pivots[i]
        if p ~= i then B[i], B[p] = B[p], B[i] end
    end
    -- forward L (unit diagonal)
    for i = 1, n do
        local bi = B[i]
        for j = 1, i - 1 do
            local lij = LU[i][j]
            if lij ~= 0 then
                local bj = B[j]
                for c = 1, k do bi[c] -= lij * bj[c] end
            end
        end
    end
    -- back U
    local X = table.create(n)
    for i = 1, n do X[i] = table.create(k, 0) end
    for i = n, 1, -1 do
        local bi = B[i]
        for c = 1, k do
            local s = bi[c]
            for j = i + 1, n do s -= LU[i][j] * X[j][c] end
            local d = LU[i][i]
            X[i][c] = if d ~= 0 then s / d else 0
        end
    end
    return X, n, k
end

local function solveTriRows(rows: MatrixRows, n: number, rhs: MatrixRows, bn: number, isUpper: boolean, unit: boolean): MatrixRows
    local out = table.create(n)
    for i = 1, n do out[i] = table.create(bn, 0) end
    if isUpper then
        for i = n, 1, -1 do
            for c = 1, bn do
                local s = rhs[i][c]
                for j = i + 1, n do s -= rows[i][j] * out[j][c] end
                out[i][c] = if unit then s else s / rows[i][i]
            end
        end
    else
        for i = 1, n do
            for c = 1, bn do
                local s = rhs[i][c]
                for j = 1, i - 1 do s -= rows[i][j] * out[j][c] end
                out[i][c] = if unit then s else s / rows[i][i]
            end
        end
    end
    return out
end

-- Split a packed LU matrix into unit lower L and upper U rows.
local function luParts(LU: MatrixRows, n: number): (MatrixRows, MatrixRows)
    local L, _, _ = zerosRows(n, n)
    local U, _, _ = zerosRows(n, n)
    for i = 1, n do
        L[i][i] = 1
        for jj = 1, n do
            if i > jj then L[i][jj] = LU[i][jj] else U[i][jj] = LU[i][jj] end
        end
    end
    return L, U
end

-- Accumulated row swaps: Pstd * A = L * U, with P = Pstd^T returned by linalg.lu.
local function pivotMatrix(pivots: {number}, n: number): MatrixRows
    local Pstd, _, _ = identityRows(n)
    for k = 1, n do
        local p = pivots[k]
        if p ~= k then Pstd[k], Pstd[p] = Pstd[p], Pstd[k] end
    end
    return Pstd
end

-- Gradient wrt the packed LU matrix from the gradients of its L and U parts:
-- grad_M = L^{-T} (strictlower(L^T gL) + upper(gU U^T)) U^{-T}. Either part may be nil.
local function luBackwardM(gL: MatrixRows, gU: MatrixRows, LU: MatrixRows, n: number): MatrixRows
    local L, U = luParts(LU, n)
    for i = 1, n do
        if U[i][i] == 0 then error("linalg.lu: gradient is undefined for a singular matrix", 0) end
    end
    local Y, _, _ = zerosRows(n, n)
    if gL ~= nil then
        local LT, _, _ = transposeRows(L, n, n)
        local LTgL = matmulRows(LT, gL, n, n, n)
        for a = 1, n do for b = 1, a - 1 do Y[a][b] += LTgL[a][b] end end
    end
    if gU ~= nil then
        local UT, _, _ = transposeRows(U, n, n)
        local gUUT = matmulRows(gU, UT, n, n, n)
        for a = 1, n do for b = a, n do Y[a][b] += gUUT[a][b] end end
    end
    local LT2, _, _ = transposeRows(L, n, n)
    local A1 = solveTriRows(LT2, n, Y, n, true, true)
    local A1T, _, _ = transposeRows(A1, n, n)
    local Z = solveTriRows(U, n, A1T, n, true, false)
    return transposeRows(Z, n, n)
end

local function rowsToTensor(shape: {number}, R: MatrixRows, m: number, n: number, dtype: Types.DType): Tensor
    local vals = table.create(m * n)
    local p = 0
    for a = 1, m do for b = 1, n do p += 1; vals[p] = R[a][b] end end
    return C.fromFlat(shape, vals, dtype)
end

-- Jacobi eigen-decomposition of a symmetric n x n matrix.
-- Returns eigenvalues (unsorted) and V (rows = components, columns = eigenvectors).
local function jacobiEigen(Ain: MatrixRows, n: number): ({number}, MatrixRows)
    local A, _, _ = copyRows(Ain, n, n)
    local V, _, _ = identityRows(n)
    for _ = 1, 100 * n * n do
        local p, q, maxv = 1, 2, 0
        for i = 1, n do
            for j = i + 1, n do
                local v = math.abs(A[i][j])
                if v > maxv then maxv = v; p = i; q = j end
            end
        end
        if n < 2 or maxv < 1e-13 then break end
        local app, aqq, apq = A[p][p], A[q][q], A[p][q]
        local phi = 0.5 * math.atan2(2 * apq, app - aqq)
        local c, s = math.cos(phi), math.sin(phi)
        -- rotate A: A' = G^T A G with G = [[c, -s], [s, c]] over (p, q)
        for k = 1, n do
            if k ~= p and k ~= q then
                local akp, akq = A[k][p], A[k][q]
                local np = c * akp + s * akq
                local nq = -s * akp + c * akq
                A[k][p] = np; A[p][k] = np
                A[k][q] = nq; A[q][k] = nq
            end
        end
        A[p][p] = c * c * app + 2 * s * c * apq + s * s * aqq
        A[q][q] = s * s * app - 2 * s * c * apq + c * c * aqq
        A[p][q] = 0; A[q][p] = 0
        -- rotate V columns: V' = V G, G = [[c, -s], [s, c]] over (p,q)
        for k = 1, n do
            local vp, vq = V[k][p], V[k][q]
            V[k][p] = c * vp + s * vq
            V[k][q] = -s * vp + c * vq
        end
    end
    local vals = table.create(n)
    for i = 1, n do vals[i] = A[i][i] end
    return vals, V
end

local function sortEigenAscending(vals: {number}, V: MatrixRows, n: number): ()
    local order = table.create(n)
    for i = 1, n do order[i] = i end
    table.sort(order, function(a, b) return vals[a] < vals[b] end)
    local outVals = table.create(n)
    local outV, _, _ = zerosRows(n, n)
    for col = 1, n do
        local src = order[col]
        outVals[col] = vals[src]
        for r = 1, n do outV[r][col] = V[r][src] end
    end
    return outVals, outV
end

local function qrRows(Ain: MatrixRows, m: number, n: number): (MatrixRows, MatrixRows)
    -- Householder QR. Returns full Q (m x m) and R (m x n) with A = Q R.
    local R, _, _ = copyRows(Ain, m, n)
    local Q, _, _ = identityRows(m)
    local steps = math.min(m, n)
    for k = 1, steps do
        local normx = 0
        for i = k, m do normx += R[i][k] * R[i][k] end
        normx = math.sqrt(normx)
        if normx > 1e-14 then
            local x1 = R[k][k]
            local alpha = if x1 >= 0 then -normx else normx
            local v = table.create(m, 0)
            v[k] = x1
            for i = k + 1, m do v[i] = R[i][k] end
            v[k] -= alpha
            local vtv = 0
            for i = k, m do vtv += v[i] * v[i] end
            if vtv > 1e-30 then
                local beta = 2 / vtv
                -- R[k:m, k:n] -= beta * v * (v^T R[k:m, k:n])
                for j = k, n do
                    local dot = 0
                    for i = k, m do dot += v[i] * R[i][j] end
                    local f = beta * dot
                    if f ~= 0 then
                        for i = k, m do R[i][j] -= f * v[i] end
                    end
                end
                -- Q[:, k:m] -= beta * (Q[:, k:m] v) * v^T
                for i = 1, m do
                    local dot = 0
                    for j = k, m do dot += Q[i][j] * v[j] end
                    local f = beta * dot
                    if f ~= 0 then
                        for j = k, m do Q[i][j] -= f * v[j] end
                    end
                end
            end
        end
        for i = k + 1, m do R[i][k] = 0 end
    end
    return Q, R
end

-- Backward for thin/complete-wide Householder QR: p = min(m, n), Q (m x p), R (p x n).
-- gQ is (m x p) or nil; gR is (p x n) or nil. Returns grad_A rows (m x n).
-- grad_A = Q gR + [(I - Q Q^T) gQ Rpp^{-T} - Q K Rpp^{-T}, 0] with
-- H = gR - (Q^T gQ Rpp^{-T}) E^T, C = -R H^T, S = C - C^T, K = strictlower(S).
local function qrGradRows(Q: MatrixRows, R: MatrixRows, m: number, n: number, gQ: MatrixRows, gR: MatrixRows): MatrixRows
    local p = math.min(m, n)
    local Qp, _, _ = zerosRows(m, p)
    local Rpp, _, _ = zerosRows(p, p)
    local Rfull, _, _ = zerosRows(p, n)
    for i = 1, m do for j = 1, p do Qp[i][j] = Q[i][j] end end
    for i = 1, p do
        for j = 1, n do Rfull[i][j] = R[i][j] end
        for j = 1, p do Rpp[i][j] = R[i][j] end
    end
    local scale = 0
    for i = 1, p do
        for j = 1, n do
            local v = math.abs(R[i][j])
            if v > scale then scale = v end
        end
    end
    for i = 1, p do
        if math.abs(Rpp[i][i]) <= 1e-12 * scale then error("linalg.qr: gradient is undefined for a numerically rank-deficient matrix (|R_ii| <= 1e-12 max|R|)", 0) end
    end
    local gQp, _, _ = zerosRows(m, p)
    if gQ ~= nil then for i = 1, m do for j = 1, p do gQp[i][j] = gQ[i][j] end end end
    local gQt, _, _ = transposeRows(gQp, m, p)           -- p x m
    local Y = solveTriRows(Rpp, p, gQt, m, true, false)  -- Rpp^{-1} gQ^T (p x m)
    local G1c, _, _ = transposeRows(Y, p, m)             -- gQ Rpp^{-T} (m x p)
    local QpT, _, _ = transposeRows(Qp, m, p)
    local QtG = matmulRows(QpT, G1c, p, m, p)            -- Q^T gQ Rpp^{-T} (p x p)
    local H, _, _ = zerosRows(p, n)
    for i = 1, p do
        for j = 1, n do
            local v = if gR ~= nil then gR[i][j] else 0
            if j <= p then v -= QtG[i][j] end
            H[i][j] = v
        end
    end
    local HT, _, _ = transposeRows(H, p, n)
    local RHt = matmulRows(Rfull, HT, p, n, p)           -- R H^T (p x p)
    local K, _, _ = zerosRows(p, p)
    for i = 1, p do
        for j = 1, i - 1 do
            K[i][j] = (-RHt[i][j]) - (-RHt[j][i])        -- strictlower(C - C^T), C = -R H^T
        end
    end
    local KT, _, _ = transposeRows(K, p, p)
    local Z = solveTriRows(Rpp, p, KT, p, true, false)   -- Rpp^{-1} K^T
    local Zt, _, _ = transposeRows(Z, p, p)
    local Mq = matmulRows(Qp, Zt, m, p, p)               -- Q K Rpp^{-T}
    local QqG = matmulRows(Qp, QtG, m, p, p)
    local gRfull, _, _ = zerosRows(p, n)
    if gR ~= nil then for i = 1, p do for j = 1, n do gRfull[i][j] = gR[i][j] end end end
    local QgR = matmulRows(Qp, gRfull, m, p, n)
    local out, _, _ = zerosRows(m, n)
    for i = 1, m do
        for j = 1, n do
            local v = QgR[i][j]
            if j <= p then v += G1c[i][j] - QqG[i][j] - Mq[i][j] end
            out[i][j] = v
        end
    end
    return out
end

local function svdRows(Ain: MatrixRows, m0: number, n0: number): (MatrixRows, {number}, MatrixRows, number, number)
    -- Returns U (m x k), S (k), Vh (k x n), m, n. Supports tall/square and wide.
    if m0 < n0 then
        local At, nm, mm = transposeRows(Ain, m0, n0) -- nm = n0 rows, mm = m0 cols (tall)
        local U2, S, Vh2 = svdRows(At, nm, mm)
        -- A^T = U2 diag(S) Vh2; A = Vh2^T diag(S) U2^T
        local U, _, _ = transposeRows(Vh2, #Vh2, #Vh2[1])
        local Vh, _, _ = transposeRows(U2, #U2, #U2[1])
        return U, S, Vh, m0, n0
    end
    local k = math.min(m0, n0)
    local B = table.create(n0)
    for i = 1, n0 do
        local row = table.create(n0, 0)
        for j = 1, n0 do
            local s = 0
            for r = 1, m0 do s += Ain[r][i] * Ain[r][j] end
            row[j] = s
        end
        B[i] = row
    end
    local eval, V = jacobiEigen(B, n0)
    local order = table.create(n0)
    for i = 1, n0 do order[i] = i end
    table.sort(order, function(a, b) return eval[a] > eval[b] end)
    local S = table.create(k)
    for i = 1, k do S[i] = math.sqrt(math.max(eval[order[i]], 0)) end
    -- Vh rows are right singular vectors sorted descending
    local Vh, _, _ = zerosRows(k, n0)
    for i = 1, k do
        local src = order[i]
        for j = 1, n0 do Vh[i][j] = V[j][src] end
    end
    -- U columns = A * v / s, filling zero-singular columns by Gram-Schmidt
    local U, _, _ = zerosRows(m0, k)
    for col = 1, k do
        local s = S[col]
        local vec = table.create(m0, 0)
        if s > 1e-12 then
            for r = 1, m0 do
                local sum = 0
                for j = 1, n0 do sum += Ain[r][j] * Vh[col][j] end
                vec[r] = sum / s
            end
        end
        -- orthogonalize against earlier columns
        for prev = 1, col - 1 do
            local d = 0
            for r = 1, m0 do d += vec[r] * U[r][prev] end
            if d ~= 0 then for r = 1, m0 do vec[r] -= d * U[r][prev] end end
        end
        local norm = 0
        for r = 1, m0 do norm += vec[r] * vec[r] end
        norm = math.sqrt(norm)
        if norm > 1e-12 then
            for r = 1, m0 do U[r][col] = vec[r] / norm end
        else
            -- complete with standard basis vector
            for cand = 1, m0 do
                local e = table.create(m0, 0)
                e[cand] = 1
                for prev = 1, col - 1 do
                    local d = 0
                    for r = 1, m0 do d += e[r] * U[r][prev] end
                    if d ~= 0 then for r = 1, m0 do e[r] -= d * U[r][prev] end end
                end
                local en = 0
                for r = 1, m0 do en += e[r] * e[r] end
                en = math.sqrt(en)
                if en > 1e-12 then
                    for r = 1, m0 do U[r][col] = e[r] / en end
                    break
                end
            end
        end
    end
    return U, S, Vh, m0, n0
end

-- Backward for thin SVD A = U diag(S) Vh with distinct non-zero singular values.
-- gU (m x k) or nil, gS (k) or nil, gVh (k x n) or nil. Returns grad_A rows (m x n).
-- A1 = skew(U^T gU), C2 = skew(Vh gVh^T);
-- W_ii = gS_i, W_ij = (A1_ij + C2_ij)/(S_j - S_i) + (A1_ij - C2_ij)/(S_i + S_j);
-- grad_A = U W Vh + (I - U U^T) gU S^{-1} Vh + U S^{-1} gVh (I - Vh^T Vh).
local function svdGradRows(U: MatrixRows, S: MatrixRows | {number}, Vh: MatrixRows, m: number, n: number, gU: MatrixRows, gS: MatrixRows | {number}, gVh: MatrixRows): MatrixRows
    local k = #S
    local gSval = if gS ~= nil then gS else nil
    if gU == nil and gVh == nil then
        -- S-only: grad_A = U diag(gS) Vh; finite even for repeated or zero singular values.
        local US, _, _ = zerosRows(m, k)
        for i = 1, m do
            for t = 1, k do US[i][t] = U[i][t] * (if gSval ~= nil then (gSval[t] or 0) else 0) end
        end
        return matmulRows(US, Vh, m, k, n)
    end
    local smax = 0
    for i = 1, k do if S[i] > smax then smax = S[i] end end
    for i = 1, k do
        if smax <= 0 or S[i] <= 1e-14 * smax then
            error("linalg.svd: gradient is undefined for a numerically rank-deficient matrix (S_i <= 1e-14 max|S|)", 0)
        end
    end
    for i = 1, k do
        for j = i + 1, k do
            if math.abs(S[i] - S[j]) <= 1e-8 * smax then
                error("linalg.svd: gradient is undefined for repeated singular values (|S_i - S_j| <= 1e-8 max|S|)", 0)
            end
        end
    end
    local gUr, _, _ = zerosRows(m, k)
    if gU ~= nil then for i = 1, m do for t = 1, k do gUr[i][t] = gU[i][t] end end end
    local gVhr, _, _ = zerosRows(k, n)
    if gVh ~= nil then for i = 1, k do for j = 1, n do gVhr[i][j] = gVh[i][j] end end end
    local UT, _, _ = transposeRows(U, m, k)
    local UtT = matmulRows(UT, gUr, k, m, k)                               -- U^T gU (k x k)
    local gVhT, _, _ = transposeRows(gVhr, k, n)
    local VgT = matmulRows(Vh, gVhT, k, n, k)                              -- Vh gVh^T (k x k)
    local W, _, _ = zerosRows(k, k)
    for i = 1, k do
        W[i][i] = if gS ~= nil then gS[i] else 0
        for j = 1, k do
            if i ~= j then
                local a1 = 0.5 * (UtT[i][j] - UtT[j][i])
                local c2 = 0.5 * (VgT[i][j] - VgT[j][i])
                W[i][j] = (a1 + c2) / (S[j] - S[i]) + (a1 - c2) / (S[i] + S[j])
            end
        end
    end
    local WVh = matmulRows(W, Vh, k, k, n)
    local out = matmulRows(U, WVh, m, k, n)                                -- U W Vh (m x n)
    local gUinv, _, _ = zerosRows(m, k)
    for i = 1, m do for t = 1, k do gUinv[i][t] = gUr[i][t] / S[t] end end
    local P1 = matmulRows(gUinv, Vh, m, k, n)                              -- gU S^{-1} Vh
    local Q1 = matmulRows(UT, P1, k, m, n)                                 -- U^T P1
    local UQ1 = matmulRows(U, Q1, m, k, n)
    local gVhinv, _, _ = zerosRows(k, n)
    for i = 1, k do for j = 1, n do gVhinv[i][j] = gVhr[i][j] / S[i] end end
    local P2 = matmulRows(U, gVhinv, m, k, n)                              -- U S^{-1} gVh
    local VhT, _, _ = transposeRows(Vh, k, n)
    local R2 = matmulRows(P2, VhT, m, n, k)                                -- P2 Vh^T
    local P2V = matmulRows(R2, Vh, m, k, n)
    local res, _, _ = zerosRows(m, n)
    for i = 1, m do
        for j = 1, n do res[i][j] = out[i][j] + P1[i][j] - UQ1[i][j] + P2[i][j] - P2V[i][j] end
    end
    return res
end

-- Public dense routines ------------------------------------------------

-- Cofactor matrix of A (entry i,j is the signed minor determinant).
-- Used by det's backward so singular inputs still get an exact gradient.
local function cofactorRows(rows: MatrixRows, n: number): (MatrixRows, number, number)
    local cof, _, _ = zerosRows(n, n)
    if n == 1 then cof[1][1] = 1; return cof, n, n end
    for i = 1, n do
        for j = 1, n do
            local minor = table.create(n - 1)
            for r = 1, n do
                if r ~= i then
                    local row = table.create(n - 1)
                    local cidx = 0
                    for c = 1, n do
                        if c ~= j then cidx += 1; row[cidx] = rows[r][c] end
                    end
                    minor[#minor + 1] = row
                end
            end
            local dv = determinantRows(minor, n - 1)
            cof[i][j] = if (i + j) % 2 == 0 then dv else -dv
        end
    end
    return cof, n, n
end

function Linalg.det(A: Tensor): Tensor
    local rows, m, n = toRows(A, "linalg.det")
    assert(m == n, "linalg.det: input must be square")
    local d = determinantRows(rows, n)
    local out = C.scalar(d, outDType(A))
    if C.Config.IsGradEnabled() and A.requires_grad then
        local cof, _, _ = cofactorRows(rows, n)
        local cofVals = table.create(n * n)
        local k = 0
        for i = 1, n do for j = 1, n do k += 1; cofVals[k] = cof[i][j] end end
        local dtype = outDType(A)
        local shape = { n, n }
        C.attachBackward(out, { A }, "linalg.det", function(_self: Tensor, grad: Tensor): {Tensor?}
            local g = grad:item()
            local vals = table.create(n * n)
            for i = 1, n * n do vals[i] = cofVals[i] * g end
            return { C.fromFlat(shape, vals, dtype) }
        end)
    end
    return out
end

function Linalg.slogdet(A: Tensor): (Tensor, Tensor)
    local rows, m, n = toRows(A, "linalg.slogdet")
    assert(m == n, "linalg.slogdet: input must be square")
    local d, sign = determinantRows(rows, n)
    local dtype = outDType(A)
    if d == 0 then
        if C.Config.IsGradEnabled() and A.requires_grad then
            error("linalg.slogdet: gradient is undefined for a singular matrix", 0)
        end
        return C.scalar(0, dtype), C.scalar(-math.huge, dtype)
    end
    local signOut = C.scalar(sign, dtype)
    local logOut = C.scalar(math.log(math.abs(d)), dtype)
    if C.Config.IsGradEnabled() and A.requires_grad then
        C.attachBackward(logOut, { A }, "linalg.slogdet", function(_self: Tensor, grad: Tensor): {Tensor?}
            local invT = Linalg.inverse(A):t():contiguous()
            return { invT:mul(grad:item()) }
        end)
    end
    return signOut, logOut
end

function Linalg.logdet(A: Tensor): Tensor
    local rows, m, n = toRows(A, "linalg.logdet")
    assert(m == n, "linalg.logdet: input must be square")
    local d = determinantRows(rows, n)
    assert(d > 0, "linalg.logdet: matrix is not positive definite")
    local out = C.scalar(math.log(d), outDType(A))
    if C.Config.IsGradEnabled() and A.requires_grad then
        C.attachBackward(out, { A }, "linalg.logdet", function(_self: Tensor, grad: Tensor): {Tensor?}
            local invT = Linalg.inverse(A):t():contiguous()
            return { invT:mul(grad:item()) }
        end)
    end
    return out
end

function Linalg.inverse(A: Tensor): Tensor
    local rows, m, n = toRows(A, "linalg.inverse")
    assert(m == n, "linalg.inverse: input must be square")
    local I, _, _ = identityRows(n)
    local X = gaussSolve(rows, n, I, n)
    assert(X ~= nil, "linalg.inverse: matrix is singular")
    local out = fromRows(X, n, n, outDType(A))
    if C.Config.IsGradEnabled() and A.requires_grad then
        C.attachBackward(out, { A }, "linalg.inv", function(_self: Tensor, grad: Tensor): {Tensor?}
            -- d(A^-1) = -A^-1 dA A^-1, so grad_A = -A^-T grad A^-T
            local invT = Linalg.inverse(A):t():contiguous()
            return { invT:matmul(grad):matmul(invT):neg() }
        end)
    end
    return out
end

function Linalg.cholesky(A: Tensor, upper: boolean?): Tensor
    local rows, m, n = toRows(A, "linalg.cholesky")
    assert(m == n, "linalg.cholesky: input must be square")
    local L, _, _ = zerosRows(n, n)
    for i = 1, n do
        for j = 1, i do
            local s = rows[i][j]
            for k = 1, j - 1 do s -= L[i][k] * L[j][k] end
            if i == j then
                assert(s > 0, "linalg.cholesky: matrix is not positive definite")
                L[i][j] = math.sqrt(s)
            else
                L[i][j] = s / L[j][j]
            end
        end
    end
    local out
    if upper == true then
        local U = select(1, transposeRows(L, n, n))
        out = fromRows(U, n, n, outDType(A))
    else
        out = fromRows(L, n, n, outDType(A))
    end
    if C.Config.IsGradEnabled() and A.requires_grad then
        local dtype = outDType(A)
        local isUpper = upper == true
        C.attachBackward(out, { A }, "linalg.cholesky", function(_self: Tensor, grad: Tensor): {Tensor?}
            local gRows, gm, gn = toRows(grad, "linalg.cholesky")
            assert(gm == n and gn == n, "linalg.cholesky backward: grad shape mismatch")
            if isUpper then gRows = select(1, transposeRows(gRows, n, n)) end
            local gL, _, _ = zerosRows(n, n)
            for i = 1, n do for j = 1, i do gL[i][j] = gRows[i][j] end end
            local gradA, _, _ = zerosRows(n, n)
            -- Reverse-mode of the forward loop. The forward reads only the lower triangle.
            for i = n, 1, -1 do
                for j = i, 1, -1 do
                    local gij = gL[i][j]
                    if gij ~= 0 then
                        if i == j then
                            local gs = gij / (2 * L[i][i])
                            gradA[i][i] += gs
                            for k = 1, i - 1 do gL[i][k] -= gs * 2 * L[i][k] end
                        else
                            local gs = gij / L[j][j]
                            gradA[i][j] += gs
                            gL[j][j] -= gij * L[i][j] / L[j][j]
                            for k = 1, j - 1 do
                                gL[i][k] -= gs * L[j][k]
                                gL[j][k] -= gs * L[i][k]
                            end
                        end
                    end
                end
            end
            return { fromRows(gradA, n, n, dtype) }
        end)
    end
    return out
end

function Linalg.cholesky_inverse(L: Tensor, upper: boolean?): Tensor
    local rows, m, n = toRows(L, "linalg.cholesky_inverse")
    assert(m == n, "linalg.cholesky_inverse: input must be square")
    local Lm = rows
    if upper == true then Lm = transposeRows(rows, n, n) end
    local I, _, _ = identityRows(n)
    local Y = gaussSolve(Lm, n, I, n)
    assert(Y ~= nil, "linalg.cholesky_inverse: singular factor")
    local Lt, _, _ = transposeRows(Lm, n, n)
    local X = gaussSolve(Lt, n, Y, n)
    assert(X ~= nil, "linalg.cholesky_inverse: singular factor")
    local dtypeL = outDType(L)
    local out = fromRows(X, n, n, dtypeL)
    if C.Config.IsGradEnabled() and L.requires_grad then
        C.attachBackward(out, { L }, "linalg.cholesky_inverse", function(_self: Tensor, grad: Tensor): {Tensor?}
            local G, gm, gn = toRows(grad, "linalg.cholesky_inverse backward")
            assert(gm == n and gn == n, "linalg.cholesky_inverse backward: grad shape mismatch")
            -- A = Lm Lm^T, X = A^-1. gradA = -X G X; gradLm = (gradA + gradA^T) Lm.
            -- W = X G^T X, so gradA = -W^T and gradLm = -(W^T + W) Lm.
            local W, _, _ = zerosRows(n, n)
            for i = 1, n do
                for j = 1, n do
                    local s = 0
                    for a = 1, n do for b = 1, n do s += X[i][a] * G[b][a] * X[b][j] end end
                    W[i][j] = s
                end
            end
            local gLm, _, _ = zerosRows(n, n)
            for i = 1, n do
                for j = 1, n do
                    local s = 0
                    for c = 1, n do s -= (W[c][i] + W[i][c]) * Lm[c][j] end
                    gLm[i][j] = s
                end
            end
            local gL = gLm
            if upper == true then gL = transposeRows(gLm, n, n) end
            return { fromRows(gL, n, n, dtypeL) }
        end)
    end
    return out
end

function Linalg.cholesky_solve(B: Tensor, L: Tensor, upper: boolean?): Tensor
    local Lrows, lm, ln = toRows(L, "linalg.cholesky_solve")
    assert(lm == ln, "linalg.cholesky_solve: L must be square")
    local n = ln
    C.check(B, "linalg.cholesky_solve")
    local vecIn = B.ndim == 1
    local Br, bm, bn
    if vecIn then
        assert(B.shape[1] == n, "linalg.cholesky_solve: B length must match L")
        local vals = C.flatTable(B)
        Br = table.create(n)
        for i = 1, n do Br[i] = { vals[i] } end
        bm, bn = n, 1
    else
        Br, bm, bn = toRows(B, "linalg.cholesky_solve")
        assert(bm == n, "linalg.cholesky_solve: B rows must match L")
    end
    local Lm = if upper == true then (transposeRows(Lrows, n, n)) else Lrows
    local Y = gaussSolve(Lm, n, Br, bn)
    assert(Y ~= nil, "linalg.cholesky_solve: singular factor")
    local Lt, _, _ = transposeRows(Lm, n, n)
    local X = gaussSolve(Lt, n, Y, bn)
    assert(X ~= nil, "linalg.cholesky_solve: singular factor")
    local dtypeB, dtypeL = outDType(B), outDType(L)
    local out
    if vecIn then
        local vals = table.create(n)
        for i = 1, n do vals[i] = X[i][1] end
        out = vectorFrom(vals, dtypeB)
    else
        out = fromRows(X, n, bn, dtypeB)
    end
    if C.Config.IsGradEnabled() and (B.requires_grad or L.requires_grad) then
        local Arows = matmulRows(Lm, Lt, n, n, n)
        C.attachBackward(out, { B, L }, "linalg.cholesky_solve", function(_self: Tensor, grad: Tensor): {Tensor?}
            local gRows
            if vecIn then
                local gv = C.flatTable(grad)
                assert(#gv == n, "linalg.cholesky_solve backward: grad length mismatch")
                gRows = table.create(n)
                for i = 1, n do gRows[i] = { gv[i] } end
            else
                local gm, gn
                gRows, gm, gn = toRows(grad, "linalg.cholesky_solve backward")
                assert(gm == n and gn == bn, "linalg.cholesky_solve backward: grad shape mismatch")
            end
            -- A = Lm Lm^T, X = A^-1 B; gB = A^-T G, Q = -gB X^T, gradLm = (Q + Q^T) Lm.
            local gB = gaussSolve(Arows, n, gRows, bn)
            assert(gB ~= nil, "linalg.cholesky_solve backward: singular factor")
            local Q, _, _ = zerosRows(n, n)
            for i = 1, n do
                for j = 1, n do
                    local s = 0
                    for c = 1, bn do s -= gB[i][c] * X[j][c] end
                    Q[i][j] = s
                end
            end
            local gLm, _, _ = zerosRows(n, n)
            for i = 1, n do
                for j = 1, n do
                    local s = 0
                    for c = 1, n do s += (Q[i][c] + Q[c][i]) * Lm[c][j] end
                    gLm[i][j] = s
                end
            end
            local gL = gLm
            if upper == true then gL = transposeRows(gLm, n, n) end
            local gradB
            if vecIn then
                local vals = table.create(n)
                for i = 1, n do vals[i] = gB[i][1] end
                gradB = vectorFrom(vals, dtypeB)
            else
                gradB = fromRows(gB, n, bn, dtypeB)
            end
            return { gradB, fromRows(gL, n, n, dtypeL) }
        end)
    end
    return out
end

function Linalg.lu(A: Tensor): (Tensor, Tensor, Tensor)
    local rows, m, n = toRows(A, "linalg.lu")
    assert(m == n, "linalg.lu: input must be square")
    local LU, pivots = luRows(rows, n)
    local L, U = luParts(LU, n)
    -- P_std swaps rows k,pivots[k] on identity; A = P_std^T L U
    local Pstd = pivotMatrix(pivots, n)
    local P, _, _ = transposeRows(Pstd, n, n)
    local dtype = outDType(A)
    local Pout = fromRows(P, n, n, dtype)
    local Lout = fromRows(L, n, n, dtype)
    local Uout = fromRows(U, n, n, dtype)
    if C.Config.IsGradEnabled() and A.requires_grad then
        local function luGrad(g: Tensor, lowerPart: boolean): MatrixRows
            local gRows, _, _ = toRows(g, "linalg.lu")
            local part, _, _ = zerosRows(n, n)
            for a = 1, n do
                for b = 1, n do
                    if lowerPart and a > b then part[a][b] = gRows[a][b]
                    elseif not lowerPart and a <= b then part[a][b] = gRows[a][b] end
                end
            end
            local M = if lowerPart then luBackwardM(part, nil, LU, n) else luBackwardM(nil, part, LU, n)
            return rowsToTensor(A.shape, matmulRows(P, M, n, n, n), n, n, dtype)
        end
        C.attachBackward(Lout, { A }, "linalg.lu", function(_self: Tensor, g: Tensor): {Tensor?}
            return { luGrad(g, true) }
        end)
        C.attachBackward(Uout, { A }, "linalg.lu", function(_self: Tensor, g: Tensor): {Tensor?}
            return { luGrad(g, false) }
        end)
    end
    return Pout, Lout, Uout
end

function Linalg.lu_factor(A: Tensor): (Tensor, Tensor)
    local rows, m, n = toRows(A, "linalg.lu_factor")
    assert(m == n, "linalg.lu_factor: input must be square")
    local LU, pivots = luRows(rows, n)
    local piv = C.fromFlat({ n }, (function()
        local t = table.create(n)
        for i = 1, n do t[i] = pivots[i] end
        return t
    end)(), Enums.DType.Int64)
    local dtype = outDType(A)
    local out = fromRows(LU, n, n, dtype)
    if C.Config.IsGradEnabled() and A.requires_grad then
        C.attachBackward(out, { A }, "linalg.lu_factor", function(_self: Tensor, g: Tensor): {Tensor?}
            local gRows, _, _ = toRows(g, "linalg.lu_factor")
            local gL, _, _ = zerosRows(n, n)
            local gU, _, _ = zerosRows(n, n)
            for a = 1, n do
                for b = 1, n do
                    if a > b then gL[a][b] = gRows[a][b] else gU[a][b] = gRows[a][b] end
                end
            end
            local M = luBackwardM(gL, gU, LU, n)
            local P, _, _ = transposeRows(pivotMatrix(pivots, n), n, n)
            return { rowsToTensor(A.shape, matmulRows(P, M, n, n, n), n, n, dtype) }
        end)
    end
    return out, piv
end

local function readPivots(pivots: Tensor, n: number, fn: string?): {number}
    local label = fn or "linalg.lu_solve"
    C.check(pivots, label)
    local vals = C.flatTable(pivots)
    assert(#vals == n, label .. ": pivots length must match LU")
    local out = table.create(n)
    for i = 1, n do out[i] = vals[i] end
    return out
end

function Linalg.lu_solve(B: Tensor, LU: Tensor, pivots: Tensor, ...: number): Tensor
    local LUrows, m, n = toRows(LU, "linalg.lu_solve")
    assert(m == n, "linalg.lu_solve: LU must be square")
    C.check(B, "linalg.lu_solve")
    local piv = readPivots(pivots, n, "linalg.lu_solve")
    local vecIn = B.ndim == 1
    local Br, k
    if vecIn then
        assert(B.shape[1] == n, "linalg.lu_solve: B length must match LU")
        local vals = C.flatTable(B)
        Br = table.create(n)
        for i = 1, n do Br[i] = { vals[i] } end
        k = 1
    else
        local bm
        Br, bm, k = toRows(B, "linalg.lu_solve")
        assert(bm == n, "linalg.lu_solve: B rows must match LU")
    end
    local X = luSolveRows(LUrows, piv, Br, n, k)
    local out
    if vecIn then
        local vals = table.create(n)
        for i = 1, n do vals[i] = X[i][1] end
        out = vectorFrom(vals, outDType(B))
    else
        out = fromRows(X, n, k, outDType(B))
    end
    if C.Config.IsGradEnabled() and (B.requires_grad or LU.requires_grad) then
        local dtypeB = outDType(B)
        local dtypeLU = outDType(LU)
        C.attachBackward(out, { B, LU }, "linalg.lu_solve", function(_self: Tensor, g: Tensor): {Tensor?}
            local gv = C.flatTable(g)
            local gRows = table.create(n)
            for i = 1, n do
                local row = table.create(k)
                for c = 1, k do row[c] = gv[(i - 1) * k + c] end
                gRows[i] = row
            end
            -- Z = L^{-T} U^{-T} G = P^T A^{-T} G; grad_B = P^T Z
            local L, U = luParts(LUrows, n)
            for i = 1, n do
                if U[i][i] == 0 then error("linalg.lu_solve: gradient is undefined for a singular matrix", 0) end
            end
            local W, _, _ = transposeRows(U, n, n)
            local Y = solveTriRows(W, n, gRows, k, false, false)
            local LT, _, _ = transposeRows(L, n, n)
            local Z = solveTriRows(LT, n, Y, k, true, true)
            local Pb, _, _ = transposeRows(pivotMatrix(piv, n), n, n)
            local gBrows = matmulRows(Pb, Z, n, n, k)
            -- grad_A = -P Z X^T; GM = P^T grad_A = -Z X^T; grad_LU = strictlower(GM U^T) + upper(L^T GM)
            local GM, _, _ = zerosRows(n, n)
            for i = 1, n do
                for j = 1, n do
                    local acc = 0
                    for c = 1, k do acc -= Z[i][c] * X[j][c] end
                    GM[i][j] = acc
                end
            end
            local UT, _, _ = transposeRows(U, n, n)
            local gLall = matmulRows(GM, UT, n, n, n)
            local gUall = matmulRows(LT, GM, n, n, n)
            local gLU, _, _ = zerosRows(n, n)
            for i = 1, n do
                for j = 1, n do
                    if i > j then gLU[i][j] = gLall[i][j] elseif i <= j then gLU[i][j] = gUall[i][j] end
                end
            end
            local gradB
            if vecIn then
                local vals = table.create(n)
                for i = 1, n do vals[i] = gBrows[i][1] end
                gradB = vectorFrom(vals, dtypeB)
            else
                gradB = fromRows(gBrows, n, k, dtypeB)
            end
            return { gradB, fromRows(gLU, n, n, dtypeLU) }
        end)
    end
    return out
end

function Linalg.lu_unpack(LU: Tensor, pivots: Tensor, unpack_data: boolean?, unpack_pivots: boolean?): (Tensor, Tensor, Tensor)
    local rows, m, n = toRows(LU, "linalg.lu_unpack")
    assert(m == n, "linalg.lu_unpack: LU must be square")
    local piv = readPivots(pivots, n, "linalg.lu_unpack")
    local dtype = outDType(LU)
    local L, U = luParts(rows, n)
    if unpack_data == false then
        L, _, _ = identityRows(n)
        U, _, _ = identityRows(n)
    end
    local Pstd = if unpack_pivots == false then identityRows(n) else pivotMatrix(piv, n)
    local P, _, _ = transposeRows(Pstd, n, n)
    local Pout = fromRows(P, n, n, dtype)
    local Lout = fromRows(L, n, n, dtype)
    local Uout = fromRows(U, n, n, dtype)
    if C.Config.IsGradEnabled() and LU.requires_grad and unpack_data ~= false then
        local function unpackGrad(g: Tensor, lowerPart: boolean): MatrixRows
            local gRows, _, _ = toRows(g, "linalg.lu_unpack")
            local gLU, _, _ = zerosRows(n, n)
            for a = 1, n do
                for b = 1, n do
                    if lowerPart and a > b then gLU[a][b] = gRows[a][b]
                    elseif not lowerPart and a <= b then gLU[a][b] = gRows[a][b] end
                end
            end
            return rowsToTensor(LU.shape, gLU, n, n, dtype)
        end
        C.attachBackward(Lout, { LU }, "linalg.lu_unpack", function(_self: Tensor, g: Tensor): {Tensor?}
            return { unpackGrad(g, true) }
        end)
        C.attachBackward(Uout, { LU }, "linalg.lu_unpack", function(_self: Tensor, g: Tensor): {Tensor?}
            return { unpackGrad(g, false) }
        end)
    end
    return Pout, Lout, Uout
end

function Linalg.qr(A: Tensor, mode: string?): (Tensor, Tensor)
    local rows, m, n = toRows(A, "linalg.qr")
    local md = mode or "reduced"
    assert(md == "reduced" or md == "complete" or md == "r", "linalg.qr: mode must be 'reduced', 'complete', or 'r'")
    if md == "complete" and m > n then
        C.refuseGrad("linalg.qr complete mode (m > n)", A)
    end
    local Q, R = qrRows(rows, m, n)
    local dtype = outDType(A)
    local p = math.min(m, n)
    local gradOn = C.Config.IsGradEnabled() and A.requires_grad
    local function attachQ(Qout: Tensor): ()
        if not gradOn then return end
        C.attachBackward(Qout, { A }, "linalg.qr", function(_self: Tensor, g: Tensor): {Tensor?}
            local gRows = toRows(g, "linalg.qr")
            return { rowsToTensor(A.shape, qrGradRows(Q, R, m, n, gRows, nil), m, n, dtype) }
        end)
    end
    local function attachR(Rout: Tensor): ()
        if not gradOn then return end
        C.attachBackward(Rout, { A }, "linalg.qr", function(_self: Tensor, g: Tensor): {Tensor?}
            local gRows = toRows(g, "linalg.qr")
            return { rowsToTensor(A.shape, qrGradRows(Q, R, m, n, nil, gRows), m, n, dtype) }
        end)
    end
    local function takeRows(src: Tensor, rn: number, cn: number): MatrixRows
        local out = table.create(rn)
        for i = 1, rn do
            local row = table.create(cn)
            for j = 1, cn do row[j] = src[i][j] end
            out[i] = row
        end
        return out
    end
    if md == "r" then
        local Rr = fromRows(takeRows(R, p, n), p, n, dtype)
        attachR(Rr)
        return Rr
    end
    if md == "complete" then
        local Qout = fromRows(Q, m, m, dtype)
        local Rout = fromRows(R, m, n, dtype)
        attachQ(Qout)
        attachR(Rout)
        return Qout, Rout
    end
    if m >= n then
        local Qout = fromRows(takeRows(Q, m, n), m, n, dtype)
        local Rout = fromRows(takeRows(R, n, n), n, n, dtype)
        attachQ(Qout)
        attachR(Rout)
        return Qout, Rout
    end
    local Qout = fromRows(Q, m, m, dtype)
    local Rout = fromRows(takeRows(R, m, n), m, n, dtype)
    attachQ(Qout)
    attachR(Rout)
    return Qout, Rout
end

function Linalg.svd(A: Tensor, full_matrices: boolean?): (Tensor, Tensor, Tensor)
    if full_matrices ~= nil and type(full_matrices) ~= "boolean" then
        error("linalg.svd: full_matrices must be true or false", 0)
    end
    local rows, m, n = toRows(A, "linalg.svd")
    local U, S, Vh = svdRows(rows, m, n)
    local k = #S
    local dtype = outDType(A)
    local Uout = fromRows(U, m, k, dtype)
    local Sout = vectorFrom(S, dtype)
    local Vhout = fromRows(Vh, k, n, dtype)
    if C.Config.IsGradEnabled() and A.requires_grad then
        C.attachBackward(Uout, { A }, "linalg.svd", function(_self: Tensor, g: Tensor): {Tensor?}
            local gRows = toRows(g, "linalg.svd")
            return { rowsToTensor(A.shape, svdGradRows(U, S, Vh, m, n, gRows, nil, nil), m, n, dtype) }
        end)
        C.attachBackward(Sout, { A }, "linalg.svd", function(_self: Tensor, g: Tensor): {Tensor?}
            local gS = C.flatTable(g)
            return { rowsToTensor(A.shape, svdGradRows(U, S, Vh, m, n, nil, gS, nil), m, n, dtype) }
        end)
        C.attachBackward(Vhout, { A }, "linalg.svd", function(_self: Tensor, g: Tensor): {Tensor?}
            local gRows = toRows(g, "linalg.svd")
            return { rowsToTensor(A.shape, svdGradRows(U, S, Vh, m, n, nil, nil, gRows), m, n, dtype) }
        end)
    end
    return Uout, Sout, Vhout
end

function Linalg.svdvals(A: Tensor): Tensor
    local rows, m, n = toRows(A, "linalg.svdvals")
    local U, S, Vh = svdRows(rows, m, n)
    local out = vectorFrom(S, outDType(A))
    if C.Config.IsGradEnabled() and A.requires_grad then
        local dtype = outDType(A)
        C.attachBackward(out, { A }, "linalg.svdvals", function(_self: Tensor, grad: Tensor): {Tensor?}
            local gv = C.flatTable(grad)
            local k = #S
            local US = table.create(m)
            local q = 0
            for i = 1, m do
                local row = table.create(k)
                for t = 1, k do row[t] = U[i][t] * (gv[t] or 0) end
                US[i] = row
            end
            local gradRows = matmulRows(US, Vh, m, k, n)
            local vals = table.create(m * n)
            local p = 0
            for i = 1, m do for j = 1, n do p += 1; vals[p] = gradRows[i][j] end end
            return { C.fromFlat(A.shape, vals, dtype) }
        end)
    end
    return out
end

local function eighResult(A: Tensor, name: string, wantVectors: boolean)
    local rows, m, n = toRows(A, name)
    assert(m == n, name .. ": input must be square")
    -- symmetrize
    local S, _, _ = zerosRows(n, n)
    for i = 1, n do
        for j = 1, n do S[i][j] = 0.5 * (rows[i][j] + rows[j][i]) end
    end
    local vals, V = jacobiEigen(S, n)
    local sorted, sortedV = sortEigenAscending(vals, V, n)
    local dtype = outDType(A)
    local grad = C.Config.IsGradEnabled() and A.requires_grad
    -- dS = V (diag(g_vals) + F .* (V^T g_V)) V^T with F[a][b] = 1 / (lambda_b - lambda_a)
    -- off the diagonal; the input is symmetrized first and dS is symmetric, so dA = dS.
    local function backwardRows(gv: {number}, gV: Tensor?): MatrixRows?
        local K, _, _ = zerosRows(n, n)
        for a = 1, n do K[a][a] = gv[a] or 0 end
        if gV ~= nil then
            for a = 1, n do
                for b = 1, n do
                    if a ~= b and math.abs(sorted[b] - sorted[a]) > 1e-12 then
                        -- only the skew part of V^T g_V pairs with the 1/(lambda_b - lambda_a) factor
                        local mab, mba = 0, 0
                        for i = 1, n do
                            mab += sortedV[i][a] * gV[i][b]
                            mba += sortedV[i][b] * gV[i][a]
                        end
                        K[a][b] = 0.5 * (mab - mba) / (sorted[b] - sorted[a])
                    end
                end
            end
        end
        local Vt, _, _ = zerosRows(n, n)
        for a = 1, n do for b = 1, n do Vt[a][b] = sortedV[b][a] end end
        local KV = matmulRows(sortedV, K, n, n, n)
        local G = matmulRows(KV, Vt, n, n, n)
        local valsFlat = table.create(n * n)
        local p = 0
        for i = 1, n do for j = 1, n do p += 1; valsFlat[p] = G[i][j] end end
        return C.fromFlat(A.shape, valsFlat, dtype)
    end
    local w = vectorFrom(sorted, dtype)
    if wantVectors then
        local Vout = fromRows(sortedV, n, n, dtype)
        if grad then
            C.attachBackward(w, { A }, name, function(_self: Tensor, g: Tensor): {Tensor?}
                return { backwardRows(C.flatTable(g), nil) }
            end)
            C.attachBackward(Vout, { A }, name, function(_self: Tensor, g: Tensor): {Tensor?}
                local gVrows, _, _ = toRows(g, name)
                return { backwardRows(table.create(n, 0), gVrows) }
            end)
        end
        return w, Vout
    end
    if grad then
        C.attachBackward(w, { A }, name, function(_self: Tensor, g: Tensor): {Tensor?}
            return { backwardRows(C.flatTable(g), nil) }
        end)
    end
    return w
end

function Linalg.eigh(A: Tensor): (Tensor, Tensor)
    return eighResult(A, "linalg.eigh", true)
end
function Linalg.eigvalsh(A: Tensor): Tensor
    return eighResult(A, "linalg.eigvalsh", false)
end

local function eigResult(A: Tensor, wantVectors: boolean)
    local name = if wantVectors then "linalg.eig" else "linalg.eigvals"
    local rows, m, n = toRows(A, name)
    assert(m == n, name .. ": input must be square")
    -- symmetric fast path uses Jacobi (real eigenvalues)
    local symmetric = true
    for i = 1, n do
        for j = i + 1, n do
            if math.abs(rows[i][j] - rows[j][i]) > 1e-10 then symmetric = false; break end
        end
        if not symmetric then break end
    end
    if C.Config.IsGradEnabled() and C.hasGrad(A) then
        if not symmetric then
            error(name .. ": backward requires a symmetric input (|A_ij - A_ji| <= 1e-10); general eigenvalues can be complex and the dtype system has no complex dtype (the forward also returns only the real diagonal for complex spectra)", 0)
        end
        -- Symmetric input: real spectrum and orthonormal vectors, same as eigh; the
        -- returned gradient is the derivative on the symmetric subspace.
        return eighResult(A, name, wantVectors)
    end
    local dtype = outDType(A)
    local vals, vecs
    if symmetric then
        local S, _, _ = zerosRows(n, n)
        for i = 1, n do for j = 1, n do S[i][j] = 0.5 * (rows[i][j] + rows[j][i]) end end
        local ev, V = jacobiEigen(S, n)
        vals, vecs = sortEigenAscending(ev, V, n)
    else
        -- shifted QR iteration (real arithmetic; converges for real spectra)
        local M, _, _ = copyRows(rows, n, n)
        local Qacc, _, _ = identityRows(n)
        for iter = 1, 300 do
            local Q, R = qrRows(M, n, n)
            local nextM, _, _ = matmulRows(R, Q, n, n, n)
            M = nextM
            local nextQ, _, _ = matmulRows(Qacc, Q, n, n, n)
            Qacc = nextQ
            local off = 0
            for i = 1, n do
                for j = 1, n do
                    if i ~= j then off += M[i][j] * M[i][j] end
                end
            end
            if math.sqrt(off) < 1e-11 then break end
        end
        vals = table.create(n)
        for i = 1, n do vals[i] = M[i][i] end
        vecs = Qacc
    end
    if wantVectors then
        return vectorFrom(vals, dtype), fromRows(vecs, n, n, dtype)
    end
    return vectorFrom(vals, dtype)
end

function Linalg.eig(A: Tensor): (Tensor, Tensor)
    return eigResult(A, true)
end
function Linalg.eigvals(A: Tensor): Tensor
    return eigResult(A, false)
end

function Linalg.solve(A: Tensor, B: Tensor, left: boolean?): Tensor
    local rows, m, n = toRows(A, "linalg.solve")
    assert(m == n, "linalg.solve: A must be square")
    C.check(B, "linalg.solve")
    local isVec = B.ndim == 1
    local k, X, out
    if isVec then
        assert(B.shape[1] == n, "linalg.solve: B length must match A")
        local vals = C.flatTable(B)
        local Br = table.create(n)
        for i = 1, n do Br[i] = { vals[i] } end
        X = gaussSolve(rows, n, Br, 1)
        assert(X ~= nil, "linalg.solve: A is singular")
        k = 1
        local valsOut = table.create(n)
        for i = 1, n do valsOut[i] = X[i][1] end
        out = vectorFrom(valsOut, outDType(B))
    else
        local Br, bm, bn = toRows(B, "linalg.solve")
        assert(bm == n, "linalg.solve: B rows must match A")
        k = bn
        X = gaussSolve(rows, n, Br, bn)
        assert(X ~= nil, "linalg.solve: A is singular")
        out = fromRows(X, n, bn, outDType(B))
    end
    if C.Config.IsGradEnabled() and (A.requires_grad or B.requires_grad) then
        local dtypeA = outDType(A)
        local dtypeB = outDType(B)
        C.attachBackward(out, { A, B }, "linalg.solve", function(_self: Tensor, grad: Tensor): {Tensor?}
            local gv = C.flatTable(grad)
            local gRows = table.create(n)
            for i = 1, n do
                local row = table.create(k)
                for c = 1, k do row[c] = gv[(i - 1) * k + c] end
                gRows[i] = row
            end
            local AT, _, _ = transposeRows(rows, n, n)
            local gB = gaussSolve(AT, n, gRows, k)
            assert(gB ~= nil, "linalg.solve backward: A is singular")
            local gArows, _, _ = zerosRows(n, n)
            for i = 1, n do
                for j = 1, n do
                    local s = 0
                    for c = 1, k do s -= gB[i][c] * X[j][c] end
                    gArows[i][j] = s
                end
            end
            local gradB
            if isVec then
                gradB = vectorFrom(C.flatTable(fromRows(gB, n, 1, dtypeB)), dtypeB)
            else
                gradB = fromRows(gB, n, k, dtypeB)
            end
            return { fromRows(gArows, n, n, dtypeA), gradB }
        end)
    end
    return out
end

function Linalg.triangular_solve(B: Tensor, A: Tensor, upper: boolean?, transpose: boolean?, unitriangular: boolean?): (Tensor, Tensor)
    local Arows, m, n = toRows(A, "linalg.triangular_solve")
    assert(m == n, "linalg.triangular_solve: A must be square")
    local M = Arows
    if transpose == true then M = transposeRows(Arows, n, n) end
    local isUpper = if upper == nil then true else upper
    local unit = unitriangular == true
    C.check(B, "linalg.triangular_solve")
    local vecIn = B.ndim == 1
    local Br, bm, bn
    if vecIn then
        assert(B.shape[1] == n, "linalg.triangular_solve: B length mismatch")
        local vals = C.flatTable(B)
        Br = table.create(n)
        for i = 1, n do Br[i] = { vals[i] } end
        bm, bn = n, 1
    else
        Br, bm, bn = toRows(B, "linalg.triangular_solve")
        assert(bm == n, "linalg.triangular_solve: B rows mismatch")
    end
    local X = table.create(n)
    for i = 1, n do X[i] = table.create(bn, 0) end
    if isUpper then
        for i = n, 1, -1 do
            for c = 1, bn do
                local s = Br[i][c]
                for j = i + 1, n do s -= M[i][j] * X[j][c] end
                X[i][c] = if unit then s else s / M[i][i]
            end
        end
    else
        for i = 1, n do
            for c = 1, bn do
                local s = Br[i][c]
                for j = 1, i - 1 do s -= M[i][j] * X[j][c] end
                X[i][c] = if unit then s else s / M[i][i]
            end
        end
    end
    local dtype = outDType(B)
    local Xt
    if vecIn then
        local out = table.create(n)
        for i = 1, n do out[i] = X[i][1] end
        Xt = vectorFrom(out, dtype)
    else
        Xt = fromRows(X, n, bn, dtype)
    end
    if C.Config.IsGradEnabled() and (B.requires_grad or A.requires_grad) then
        local dtypeA = outDType(A)
        C.attachBackward(Xt, { B, A }, "linalg.triangular_solve", function(_self: Tensor, grad: Tensor): {Tensor?}
            local gv = C.flatTable(grad)
            local gRows = table.create(n)
            for i = 1, n do
                local row = table.create(bn)
                for c = 1, bn do row[c] = gv[(i - 1) * bn + c] end
                gRows[i] = row
            end
            local MT, _, _ = transposeRows(M, n, n)
            local gB = solveTriRows(MT, n, gRows, bn, not isUpper, unit)
            local gM, _, _ = zerosRows(n, n)
            for i = 1, n do
                for j = 1, n do
                    local inTri = if isUpper then j >= i else j <= i
                    if inTri and not (unit and i == j) then
                        local s = 0
                        for c = 1, bn do s -= gB[i][c] * X[j][c] end
                        gM[i][j] = s
                    end
                end
            end
            local gArows = gM
            if transpose == true then
                gArows = transposeRows(gM, n, n)
            end
            local gradB
            if vecIn then
                local vals = table.create(n)
                for i = 1, n do vals[i] = gB[i][1] end
                gradB = vectorFrom(vals, dtype)
            else
                gradB = fromRows(gB, n, bn, dtype)
            end
            return { gradB, fromRows(gArows, n, n, dtypeA) }
        end)
    end
    return Xt, fromRows(M, n, n, outDType(A))
end

local function pinvRows(A: MatrixRows, m: number, n: number, rcond: number?): (MatrixRows, number, number, {number})
    local U, S, Vh = svdRows(A, m, n)
    local k = #S
    local maxS = if k > 0 then S[1] else 0
    local tol = (rcond or 1e-15) * maxS
    -- pinv = V * diag(1/s) * U^T, V = Vh^T (n x k), U^T (k x m)
    local out, _, _ = zerosRows(n, m)
    for idx = 1, k do
        local s = S[idx]
        if s > tol and s > 1e-300 then
            local inv = 1 / s
            for i = 1, n do
                local vij = Vh[idx][i]
                if vij ~= 0 then
                    for j = 1, m do out[i][j] += inv * vij * U[j][idx] end
                end
            end
        end
    end
    return out, n, m, S
end

function Linalg.pinverse(A: Tensor, rcond: number?): Tensor
    local rows, m, n = toRows(A, "linalg.pinverse")
    local P, pm, pn, S = pinvRows(rows, m, n, rcond)
    local dtype = outDType(A)
    local out = fromRows(P, pm, pn, dtype)
    if C.Config.IsGradEnabled() and C.hasGrad(A) then
        -- Full-rank pseudoinverse: G = -P^T gP P^T + (I_m - A P) gP^T P P^T + P^T P gP^T (I_n - A^T P^T)
        C.attachBackward(out, { A }, "linalg.pinverse", function(_self: Tensor, grad: Tensor): {Tensor?}
            local gP, gm, gn = toRows(grad, "linalg.pinverse backward")
            assert(gm == n and gn == m, "linalg.pinverse backward: grad shape mismatch")
            local maxS = 0
            for i = 1, #S do if S[i] > maxS then maxS = S[i] end end
            local tol = (rcond or 1e-15) * maxS
            for i = 1, #S do
                if maxS <= 0 or S[i] <= tol then
                    error("linalg.pinverse: gradient is undefined for a rank-deficient matrix (S_i <= rcond * max|S|)", 0)
                end
            end
            local PT, _, _ = transposeRows(P, n, m)
            local gPT, _, _ = transposeRows(gP, n, m)
            local T1 = matmulRows(matmulRows(PT, gP, m, n, m), PT, m, m, n)
            local PPt = matmulRows(P, PT, n, m, n)
            local PtP = matmulRows(PT, P, m, n, m)
            local AP = matmulRows(rows, P, m, n, m)
            local M, _, _ = zerosRows(m, m)
            for i = 1, m do for j = 1, m do M[i][j] = (if i == j then 1 else 0) - AP[i][j] end end
            local T2 = matmulRows(matmulRows(M, gPT, m, m, n), PPt, m, n, n)
            local AT, _, _ = transposeRows(rows, m, n)
            local APt = matmulRows(AT, PT, n, m, n)
            local N, _, _ = zerosRows(n, n)
            for i = 1, n do for j = 1, n do N[i][j] = (if i == j then 1 else 0) - APt[i][j] end end
            local T3 = matmulRows(matmulRows(PtP, gPT, m, m, n), N, m, n, n)
            local gA, _, _ = zerosRows(m, n)
            for i = 1, m do for j = 1, n do gA[i][j] = -T1[i][j] + T2[i][j] + T3[i][j] end end
            return { fromRows(gA, m, n, dtype) }
        end)
    end
    return out
end

function Linalg.lstsq(A: Tensor, B: Tensor, rcond: number?, driver: string?): (Tensor, Tensor, number, Tensor)
    if C.Config.IsGradEnabled() and (C.hasGrad(A) or C.hasGrad(B)) then
        error("linalg.lstsq: backward is not implemented; the returned rank and singular values have no gradient", 0)
    end
    local rows, m, n = toRows(A, "linalg.lstsq")
    C.check(B, "linalg.lstsq")
    local vecIn = B.ndim == 1
    local Br, bm, bn
    if vecIn then
        assert(B.shape[1] == m, "linalg.lstsq: B length must match A rows")
        local vals = C.flatTable(B)
        Br = table.create(m)
        for i = 1, m do Br[i] = { vals[i] } end
        bm, bn = m, 1
    else
        Br, bm, bn = toRows(B, "linalg.lstsq")
        assert(bm == m, "linalg.lstsq: B rows must match A rows")
    end
    -- normal equations: X = pinv(A) * B
    local P, pn, pm = pinvRows(rows, m, n, rcond)
    local X = matmulRows(P, Br, n, m, bn)
    -- residual = B - A X (Frobenius norm)
    local AX = matmulRows(rows, X, m, n, bn)
    local resSq = 0
    for i = 1, m do for j = 1, bn do
        local d = Br[i][j] - AX[i][j]
        resSq += d * d
    end end
    local rank = Linalg.matrix_rank(A)
    local svals = Linalg.svdvals(A)
    local dtype = outDType(B)
    local Xt
    if vecIn then
        local out = table.create(n)
        for i = 1, n do out[i] = X[i][1] end
        Xt = vectorFrom(out, dtype)
    else
        Xt = fromRows(X, n, bn, dtype)
    end
    return Xt, C.scalar(math.sqrt(resSq), dtype), rank, svals
end

function Linalg.matrix_rank(A: Tensor, rtol: number?, ...: number): number
    if C.Config.IsGradEnabled() and C.hasGrad(A) then
        error("linalg.matrix_rank: has no gradient (it returns a rank integer and is locally constant almost everywhere)", 0)
    end
    local rows, m, n = toRows(A, "linalg.matrix_rank")
    local M, _, _ = copyRows(rows, m, n)
    local maxAbs = 0
    for i = 1, m do for j = 1, n do maxAbs = math.max(maxAbs, math.abs(M[i][j])) end end
    local tol = (rtol or (math.max(m, n) * 1e-7)) * maxAbs
    if tol <= 0 then tol = 1e-12 end
    local rank = 0
    local row = 1
    for col = 1, n do
        if row > m then break end
        local piv, best = row, math.abs(M[row][col])
        for r = row + 1, m do
            local v = math.abs(M[r][col])
            if v > best then best = v; piv = r end
        end
        if best > tol then
            if piv ~= row then M[row], M[piv] = M[piv], M[row] end
            local d = M[row][col]
            for r = row + 1, m do
                local factor = M[r][col] / d
                if factor ~= 0 then
                    for j = col, n do M[r][j] -= factor * M[row][j] end
                end
            end
            rank += 1
            row += 1
        end
    end
    return rank
end

function Linalg.matrix_power(A: Tensor, n: number): Tensor
    local rows, m, d = toRows(A, "linalg.matrix_power")
    assert(m == d, "linalg.matrix_power: input must be square")
    assert(n == math.floor(n), "linalg.matrix_power: exponent must be an integer")
    local base = rows
    local neg = n < 0
    if neg then
        local I, _, _ = identityRows(m)
        local invX = gaussSolve(rows, m, I, m)
        assert(invX ~= nil, "linalg.matrix_power: matrix is singular")
        base = invX
        n = -n
    end
    local result, rm, rn = identityRows(m)
    local power = base
    local e = n
    while e > 0 do
        if e % 2 == 1 then
            result = matmulRows(result, power, m, m, m)
        end
        e = e // 2
        if e > 0 then power = matmulRows(power, power, m, m, m) end
    end
    local out = fromRows(result, m, m, outDType(A))
    if C.Config.IsGradEnabled() and A.requires_grad then
        local dtype = outDType(A)
        C.attachBackward(out, { A }, "linalg.matrix_power", function(_self: Tensor, grad: Tensor): {Tensor?}
            local gRows, gm, gn = toRows(grad, "linalg.matrix_power backward")
            assert(gm == m and gn == m, "linalg.matrix_power backward: grad shape mismatch")
            local gArows
            if n == 0 then
                gArows, _, _ = zerosRows(m, m)
            else
                local BT, _, _ = transposeRows(base, m, m)
                local Irows, _, _ = identityRows(m)
                local powers = { Irows }
                for k = 2, n do powers[k] = matmulRows(powers[k - 1], BT, m, m, m) end
                local sumRows, _, _ = zerosRows(m, m)
                for k = 0, n - 1 do
                    local term = matmulRows(powers[n - k], gRows, m, m, m)
                    term = matmulRows(term, powers[k + 1], m, m, m)
                    for i = 1, m do for j = 1, m do sumRows[i][j] += term[i][j] end end
                end
                if neg then
                    local tmp = matmulRows(BT, sumRows, m, m, m)
                    gArows = matmulRows(tmp, BT, m, m, m)
                    for i = 1, m do for j = 1, m do gArows[i][j] = -gArows[i][j] end end
                else
                    gArows = sumRows
                end
            end
            return { fromRows(gArows, m, m, dtype) }
        end)
    end
    return out
end

local function expRows(Ain: MatrixRows, n: number): MatrixRows
    local rows, _, _ = copyRows(Ain, n, n)
    -- Scaling and squaring keeps the Taylor series in a stable range.
    local normInf = 0
    for i = 1, n do
        local s = 0
        for j = 1, n do s += math.abs(rows[i][j]) end
        normInf = math.max(normInf, s)
    end
    local scaleSteps = 0
    if normInf > 0.5 then
        scaleSteps = math.max(0, math.ceil(math.log(normInf / 0.5) / math.log(2)))
    end
    local scale = 2 ^ scaleSteps
    for i = 1, n do for j = 1, n do rows[i][j] /= scale end end
    local result, _, _ = identityRows(n)
    local term, _, _ = identityRows(n)
    for k = 1, 40 do
        term = matmulRows(term, rows, n, n, n)
        local maxAbs = 0
        for i = 1, n do
            for j = 1, n do
                term[i][j] /= k
                result[i][j] += term[i][j]
                maxAbs = math.max(maxAbs, math.abs(term[i][j]))
            end
        end
        if maxAbs < 1e-16 then break end
    end
    for _ = 1, scaleSteps do result = matmulRows(result, result, n, n, n) end
    return result
end

function Linalg.matrix_exp(A: Tensor): Tensor
    local rows, n, d = toRows(A, "linalg.matrix_exp")
    assert(n == d, "linalg.matrix_exp: input must be square")
    local dtype = outDType(A)
    local out = fromRows(expRows(rows, n), n, n, dtype)
    if C.Config.IsGradEnabled() and C.hasGrad(A) then
        -- grad_A = upper-right block of exp([[A^T, g], [0, A^T]])
        C.attachBackward(out, { A }, "linalg.matrix_exp", function(_self: Tensor, grad: Tensor): {Tensor?}
            local gRows, gm, gn = toRows(grad, "linalg.matrix_exp backward")
            assert(gm == n and gn == n, "linalg.matrix_exp backward: grad shape mismatch")
            local AT, _, _ = transposeRows(rows, n, n)
            local B, _, _ = zerosRows(2 * n, 2 * n)
            for i = 1, n do
                for j = 1, n do
                    B[i][j] = AT[i][j]
                    B[i + n][j + n] = AT[i][j]
                    B[i][j + n] = gRows[i][j]
                end
            end
            local EB = expRows(B, 2 * n)
            local gA, _, _ = zerosRows(n, n)
            for i = 1, n do for j = 1, n do gA[i][j] = EB[i][n + j] end end
            return { fromRows(gA, n, n, dtype) }
        end)
    end
    return out
end

function Linalg.cond(A: Tensor, p: NormOrder?): Tensor
    if C.Config.IsGradEnabled() and C.hasGrad(A) then
        error("linalg.cond: backward is not implemented; cond is not smooth at repeated singular values (s_max/s_min)", 0)
    end
    local rows, m, n = toRows(A, "linalg.cond")
    local pv = p
    if pv == nil or pv == 2 or pv == "fro" or pv == "nuc" then
        local _, S, _ = svdRows(rows, m, n)
        local k = #S
        assert(k > 0 and S[k] > 0, "linalg.cond: matrix is singular")
        if pv == "nuc" then
            local sum = 0
            for i = 1, k do sum += S[i] end
            -- nuclear norm over spectral norm
            return C.scalar(sum / S[1], outDType(A))
        end
        local prod = 1
        for i = 1, k do prod *= S[i] end
        -- fro: ||A||_F * ||A^-1||_F = sqrt(sum s^2 * sum 1/s^2)
        if pv == "fro" then
            local s1, s2 = 0, 0
            for i = 1, k do s1 += S[i] * S[i]; s2 += 1 / (S[i] * S[i]) end
            return C.scalar(math.sqrt(s1 * s2), outDType(A))
        end
        return C.scalar(S[1] / S[k], outDType(A))
    end
    -- 1 / inf norms: ||A|| * ||A^-1||
    local inv = Linalg.inverse(A)
    local invRows, _, _ = toRows(inv, "linalg.cond")
    local function normMat(R: MatrixRows, mm: number, nn: number, kind: number | string): number
        if kind == 1 then
            local best = 0
            for j = 1, nn do
                local s = 0
                for i = 1, mm do s += math.abs(R[i][j]) end
                best = math.max(best, s)
            end
            return best
        end
        local best = 0
        for i = 1, mm do
            local s = 0
            for j = 1, nn do s += math.abs(R[i][j]) end
            best = math.max(best, s)
        end
        return best
    end
    if pv ~= 1 and pv ~= math.huge then
        error("linalg.cond: p must be 1, 2, 'fro', 'nuc', or math.huge")
    end
    return C.scalar(normMat(rows, m, n, pv) * normMat(invRows, n, m, pv), outDType(A))
end

function Linalg.vector_norm(x: Tensor, ord: NormOrder?, dim: number?, keepdim: boolean?): Tensor
    C.check(x, "linalg.vector_norm")
    local p = ord
    if p == nil then p = 2 end
    local d = dim
    local keep = keepdim == true
    local absx = x:abs()
    if type(p) == "string" then
        if p == "inf" then p = math.huge
        elseif p == "fro" then p = 2
        elseif p == "nuc" then p = 1
        else error("linalg.vector_norm: unknown ord " .. tostring(ord)) end
    end
    if d == nil then
        if p == 0 then
            local nz = absx:map(function(v: number): number return if v ~= 0 then 1 else 0 end,
                function(_: number): number return 0 end)
            return nz:sum()
        end
        if p == math.huge then return absx:max() end
        if p == -math.huge then return absx:min() end
        if p == 1 then return absx:sum() end
        return absx:pow(p):sum():pow(1 / p)
    end
    local dd = C.dim(d, x.ndim, "linalg.vector_norm")
    if p == 0 then
        local nz = absx:map(function(v: number): number return if v ~= 0 then 1 else 0 end,
            function(_: number): number return 0 end)
        return nz:sum(dd, keep)
    end
    if p == math.huge then return absx:max(dd, keep) end
    if p == -math.huge then return absx:min(dd, keep) end
    if p == 1 then return absx:sum(dd, keep) end
    return absx:pow(p):sum(dd, keep):pow(1 / p)
end

function Linalg.matrix_norm(A: Tensor, ord: NormOrder?, dim: DimArg?, keepdim: boolean?): Tensor
    local rows, m, n = toRows(A, "linalg.matrix_norm")
    local p = ord
    local value = 0
    local kind = "fro"
    local bestRow, bestCol = 1, 1
    local U, S, Vh = nil, nil, nil
    if p == nil or p == "fro" then
        local s = 0
        for i = 1, m do for j = 1, n do s += rows[i][j] * rows[i][j] end end
        value = math.sqrt(s)
    elseif p == "nuc" then
        kind = "nuc"
        U, S, Vh = svdRows(rows, m, n)
        local s = 0
        for i = 1, #S do s += S[i] end
        value = s
    elseif p == 1 then
        kind = "one"
        local best = -1
        for j = 1, n do
            local s = 0
            for i = 1, m do s += math.abs(rows[i][j]) end
            if s > best then best = s; bestCol = j end
        end
        value = if best < 0 then 0 else best
    elseif p == math.huge then
        kind = "inf"
        local best = -1
        for i = 1, m do
            local s = 0
            for j = 1, n do s += math.abs(rows[i][j]) end
            if s > best then best = s; bestRow = i end
        end
        value = if best < 0 then 0 else best
    elseif p == 2 then
        kind = "two"
        U, S, Vh = svdRows(rows, m, n)
        value = S[1] or 0
    else
        error("linalg.matrix_norm: ord must be 1, 2, math.huge, 'fro', or 'nuc'")
    end
    local out = C.scalar(value, outDType(A))
    if C.Config.IsGradEnabled() and A.requires_grad then
        local dtype = outDType(A)
        C.attachBackward(out, { A }, "linalg.matrix_norm", function(_self: Tensor, grad: Tensor): {Tensor?}
            local g = grad:item()
            local vals = table.create(m * n)
            local k = 0
            if kind == "fro" then
                local inv = if value > 0 then g / value else 0
                for i = 1, m do for j = 1, n do k += 1; vals[k] = rows[i][j] * inv end end
            elseif kind == "one" then
                for i = 1, m do
                    for j = 1, n do
                        k += 1
                        vals[k] = if j == bestCol then g * (if rows[i][j] > 0 then 1 elseif rows[i][j] < 0 then -1 else 0) else 0
                    end
                end
            elseif kind == "inf" then
                for i = 1, m do
                    for j = 1, n do
                        k += 1
                        vals[k] = if i == bestRow then g * (if rows[i][j] > 0 then 1 elseif rows[i][j] < 0 then -1 else 0) else 0
                    end
                end
            elseif kind == "nuc" then
                local uv = matmulRows(U, Vh, m, #S, n)
                for i = 1, m do for j = 1, n do k += 1; vals[k] = uv[i][j] * g end end
            else
                for i = 1, m do
                    for j = 1, n do
                        k += 1
                        vals[k] = g * (U[i][1] or 0) * (Vh[1][j] or 0)
                    end
                end
            end
            return { C.fromFlat(A.shape, vals, dtype) }
        end)
    end
    return out
end

function Linalg.norm(A: Tensor, ord: NormOrder?, dim: DimArg?, keepdim: boolean?): Tensor
    if dim == nil and A.ndim == 2 then return Linalg.matrix_norm(A, ord) end
    return Linalg.vector_norm(A, ord, dim, keepdim)
end

-- General contractions and matrix helpers --------------------------------

function Linalg.tensordot(a: Tensor, b: Tensor, dims: TensorDims?, out_dims: DimArg?): Tensor
    C.check(a, "linalg.tensordot")
    C.check(b, "linalg.tensordot")
    local dA: {number}, dB: {number}
    if dims == nil or dims == 2 then
        dA = { a.ndim }; dB = { 1 } -- contract last of a and first of b
    elseif type(dims) == "number" then
        dA = table.create(dims); dB = table.create(dims)
        for i = 1, dims do dA[i] = a.ndim - dims + i; dB[i] = i end
    elseif type(dims) == "table" then
        if type(dims[1]) == "table" then
            dA = table.create(#dims[1]); dB = table.create(#dims[2])
            for i = 1, #dims[1] do dA[i] = C.dim(dims[1][i], a.ndim, "tensordot"); dB[i] = C.dim(dims[2][i], b.ndim, "tensordot") end
        else
            dA = table.create(#dims); dB = table.create(#dims)
            for i = 1, #dims do dA[i] = C.dim(dims[i], a.ndim, "tensordot"); dB[i] = C.dim(dims[i], b.ndim, "tensordot") end
        end
    else
        error("linalg.tensordot: dims must be a number or table")
    end
    assert(#dA == #dB and #dA > 0, "linalg.tensordot: dim lists must match")
    for i = 1, #dA do
        assert(a.shape[dA[i]] == b.shape[dB[i]],
            string.format("linalg.tensordot: dim size mismatch (%d vs %d)", a.shape[dA[i]], b.shape[dB[i]]))
    end
    local freeA, freeB = {}, {}
    local contractedA, contractedB = {}, {}
    for d = 1, a.ndim do if not C.contains(dA, d) then freeA[#freeA + 1] = d else contractedA[#contractedA + 1] = d end end
    for d = 1, b.ndim do if not C.contains(dB, d) then freeB[#freeB + 1] = d else contractedB[#contractedB + 1] = d end end
    local outShape = {}
    for i = 1, #freeA do outShape[#outShape + 1] = a.shape[freeA[i]] end
    for i = 1, #freeB do outShape[#outShape + 1] = b.shape[freeB[i]] end
    local av, bv = C.flatTable(a), C.flatTable(b)
    local aSt, bSt = C.stridesOf(a.shape), C.stridesOf(b.shape)
    local cShape = {}
    for i = 1, #dA do cShape[i] = a.shape[dA[i]] end
    local cSt = C.stridesOf(cShape)
    local cCount = C.prod(cShape)
    local outCount = C.prod(outShape)
    local out = table.create(outCount, 0)
    local outSt = C.stridesOf(outShape)
    local aCoords = table.create(a.ndim, 1)
    local bCoords = table.create(b.ndim, 1)
    local oCoords = table.create(#outShape, 1)
    local cCoords = table.create(#cShape, 1)
    for oi = 1, outCount do
        local coords = C.coordOf(oi - 1, outShape, outSt)
        for i = 1, #freeA do aCoords[freeA[i]] = coords[i] end
        for i = 1, #freeB do bCoords[freeB[i]] = coords[#freeA + i] end
        local sum = 0
        for ci = 1, cCount do
            local cc = C.coordOf(ci - 1, cShape, cSt)
            for i = 1, #dA do
                aCoords[dA[i]] = cc[i]
                bCoords[dB[i]] = cc[i]
            end
            local af = C.flatOf(aCoords, aSt) + 1
            local bf = C.flatOf(bCoords, bSt) + 1
            sum += av[af] * bv[bf]
        end
        out[oi] = sum
    end
    local dtype = C.Promote.Promote(a.dtype, b.dtype)
    local outT = C.fromFlat(outShape, out, dtype)
    if C.Config.IsGradEnabled() and (a.requires_grad or b.requires_grad) then
        local dtypeA, dtypeB = outDType(a), outDType(b)
        C.attachBackward(outT, { a, b }, "linalg.tensordot", function(_self: Tensor, grad: Tensor): {Tensor?}
            local gv = C.flatTable(grad)
            local ga = table.create(a.numel, 0)
            local gb = table.create(b.numel, 0)
            for oi = 1, outCount do
                local g = gv[oi]
                local coords = C.coordOf(oi - 1, outShape, outSt)
                for i = 1, #freeA do aCoords[freeA[i]] = coords[i] end
                for i = 1, #freeB do bCoords[freeB[i]] = coords[#freeA + i] end
                for ci = 1, cCount do
                    local cc = C.coordOf(ci - 1, cShape, cSt)
                    for i = 1, #dA do
                        aCoords[dA[i]] = cc[i]
                        bCoords[dB[i]] = cc[i]
                    end
                    local af = C.flatOf(aCoords, aSt) + 1
                    local bf = C.flatOf(bCoords, bSt) + 1
                    ga[af] += g * bv[bf]
                    gb[bf] += g * av[af]
                end
            end
            return { C.fromFlat(a.shape, ga, dtypeA), C.fromFlat(b.shape, gb, dtypeB) }
        end)
    end
    return outT
end

function Linalg.inner(a: Tensor, b: Tensor): Tensor
    C.check(a, "linalg.inner")
    C.check(b, "linalg.inner")
    assert(a.ndim >= 1 and b.ndim >= 1, "linalg.inner: inputs must have at least 1 dim")
    assert(a.shape[a.ndim] == b.shape[b.ndim], "linalg.inner: last dimensions must match")
    return Linalg.tensordot(a, b, { { a.ndim }, { b.ndim } })
end

function Linalg.ger(a: Tensor, b: Tensor): Tensor
    C.check(a, "linalg.ger")
    C.check(b, "linalg.ger")
    local av, bv = C.flatTable(a), C.flatTable(b)
    assert(#av >= 1 and #bv >= 1, "linalg.ger: empty vector")
    local out = table.create(#av * #bv)
    local k = 0
    for i = 1, #av do
        for j = 1, #bv do k += 1; out[k] = av[i] * bv[j] end
    end
    local dtype = C.Promote.Promote(a.dtype, b.dtype)
    local outT = C.fromFlat({ #av, #bv }, out, dtype)
    if C.Config.IsGradEnabled() and (a.requires_grad or b.requires_grad) then
        local na, nb = #av, #bv
        local dtypeA, dtypeB = outDType(a), outDType(b)
        C.attachBackward(outT, { a, b }, "linalg.ger", function(_self: Tensor, grad: Tensor): {Tensor?}
            local gv = C.flatTable(grad)
            local ga, gb = table.create(na, 0), table.create(nb, 0)
            local kk = 0
            for i = 1, na do
                local ai = av[i]
                local s = 0
                for j = 1, nb do
                    kk += 1
                    local g = gv[kk]
                    s += g * bv[j]
                    gb[j] += g * ai
                end
                ga[i] = s
            end
            return { C.fromFlat(a.shape, ga, dtypeA), C.fromFlat(b.shape, gb, dtypeB) }
        end)
    end
    return outT
end

function Linalg.addr(input: Tensor, vec1: Tensor, vec2: Tensor, beta: number?, alpha: number?): Tensor
    local b = beta or 1
    local al = alpha or 1
    local outerT = Linalg.ger(vec1, vec2)
    assert(input.shape[1] == outerT.shape[1] and input.shape[2] == outerT.shape[2], "linalg.addr: shape mismatch")
    if b == 0 then return outerT:mul(al) end
    return input:mul(b):add(outerT:mul(al))
end

function Linalg.addbmm(input: Tensor, batch1: Tensor, batch2: Tensor, beta: number?, alpha: number?): Tensor
    C.check(batch1, "linalg.addbmm"); C.check(batch2, "linalg.addbmm")
    assert(batch1.ndim == 3 and batch2.ndim == 3, "linalg.addbmm: batch1/batch2 must be 3-D")
    local B = batch1.shape[1]
    local s: Tensor? = nil
    for i = 1, B do
        local mm = batch1:select(1, i):matmul(batch2:select(1, i))
        s = if s == nil then mm else s:add(mm)
    end
    local total = s or C.newTensor({ batch1.shape[2], batch2.shape[3] }, input.dtype)
    local b = beta or 1
    local al = alpha or 1
    if b == 0 then return total:mul(al) end
    return input:mul(b):add(total:mul(al))
end

function Linalg.baddbmm(input: Tensor, batch1: Tensor, batch2: Tensor, beta: number?, alpha: number?): Tensor
    C.check(batch1, "linalg.baddbmm"); C.check(batch2, "linalg.baddbmm")
    assert(batch1.ndim == 3 and batch2.ndim == 3, "linalg.baddbmm: batch1/batch2 must be 3-D")
    local B = batch1.shape[1]
    local b, al = beta or 1, alpha or 1
    local parts: {Tensor} = {}
    for i = 1, B do
        local mm = batch1:select(1, i):matmul(batch2:select(1, i))
        parts[i] = if b == 0 then mm:mul(al) else input:select(1, i):mul(b):add(mm:mul(al))
    end
    assert(#parts > 0, "linalg.baddbmm: empty batch")
    return parts[1]:stack(parts, 2, 1)
end

function Linalg.addcmul(input: Tensor, t1: Tensor, t2: Tensor, value: number?): Tensor
    local v = value or 1
    return input:add(t1:mul(t2):mul(v))
end

function Linalg.addcdiv(input: Tensor, t1: Tensor, t2: Tensor, value: number?): Tensor
    local v = value or 1
    return input:add(t1:div(t2):mul(v))
end

function Linalg.addmv(input: Tensor, mat: Tensor, vec: Tensor, beta: number?, alpha: number?): Tensor
    local b, al = beta or 1, alpha or 1
    local mv = mat:mv(vec)
    if b == 0 then return mv:mul(al) end
    return input:mul(b):add(mv:mul(al))
end

function Linalg.chain_matmul(...: Tensor): Tensor
    local n = select("#", ...)
    assert(n >= 1, "linalg.chain_matmul: need at least one matrix")
    local result = select(1, ...)
    for i = 2, n do result = result:matmul(select(i, ...)) end
    return result
end

function Linalg.vander(x: Tensor, N: number?, increasing: boolean?): Tensor
    C.check(x, "linalg.vander")
    local vals = C.flatTable(x)
    local n = N or #vals
    local inc = increasing == true
    local out = table.create(#vals * n)
    local k = 0
    for i = 1, #vals do
        if inc then
            local p = 1
            for j = 1, n do k += 1; out[k] = p; p *= vals[i] end
        else
            for j = 1, n do k += 1; out[k] = vals[i] ^ (n - j) end
        end
    end
    local outT = C.fromFlat({ #vals, n }, out, x.dtype)
    if C.Config.IsGradEnabled() and x.requires_grad then
        local nx = #vals
        local dt = outDType(x)
        C.attachBackward(outT, { x }, "linalg.vander", function(_self: Tensor, grad: Tensor): {Tensor?}
            local gv = C.flatTable(grad)
            local gx = table.create(nx, 0)
            local kk = 0
            for i = 1, nx do
                local v = vals[i]
                local acc = 0
                for j = 1, n do
                    kk += 1
                    local p = if inc then j - 1 else n - j
                    if p == 1 then acc += gv[kk]
                    elseif p > 1 then acc += gv[kk] * p * (v ^ (p - 1)) end
                end
                gx[i] = acc
            end
            return { C.fromFlat(x.shape, gx, dt) }
        end)
    end
    return outT
end

local function covBackward(x: Tensor, vars: {Tensor}, nv: number, obs: number, means: {number}, denom: number, G: {Tensor}, rv: boolean): Tensor
    local dc = table.create(nv)
    for k = 1, nv do
        local row = table.create(obs, 0)
        for o = 1, obs do
            local acc = 0
            for j = 1, nv do
                acc += (G[k][j] + G[j][k]) * (vars[j][o] - means[j])
            end
            row[o] = acc / denom
        end
        local avg = 0
        for o = 1, obs do avg += row[o] end
        avg /= obs
        for o = 1, obs do row[o] -= avg end
        dc[k] = row
    end
    local gx = table.create(C.prod(x.shape), 0)
    if x.ndim == 1 then
        for o = 1, obs do gx[o] = dc[1][o] end
    elseif rv then
        local _, m, n = toRows(x, "linalg.cov")
        for i = 1, m do for o = 1, n do gx[(i - 1) * n + o] = dc[i][o] end end
    else
        local _, m, n = toRows(x, "linalg.cov")
        for j = 1, n do for o = 1, m do gx[(o - 1) * n + j] = dc[j][o] end end
    end
    return C.fromFlat(x.shape, gx, outDType(x))
end

function Linalg.cov(x: Tensor, rowvar: boolean?, fweights: Tensor?, aweights: Tensor?): Tensor
    C.refuseGrad("linalg.cov", fweights, aweights)
    C.check(x, "linalg.cov")
    local rv = if rowvar == nil then true else rowvar
    -- Build data as variables x observations
    local vars: {Tensor} = {}
    if x.ndim == 1 then
        local vals = C.flatTable(x)
        vars[1] = vals
    elseif x.ndim == 2 then
        local rows, m, n = toRows(x, "linalg.cov")
        if rv then
            for i = 1, m do vars[i] = rows[i] end
            vars.obs = n
        else
            for j = 1, n do
                local col = table.create(m)
                for i = 1, m do col[i] = rows[i][j] end
                vars[j] = col
            end
            vars.obs = m
        end
    else
        error("linalg.cov: input must be 1-D or 2-D")
    end
    local nv = #vars
    local obs = x.ndim == 1 and #vars[1] or vars.obs
    local means = table.create(nv)
    for i = 1, nv do
        local s = 0
        for j = 1, obs do s += vars[i][j] end
        means[i] = s / obs
    end
    local out = table.create(nv * nv)
    local k = 0
    local denom = obs - 1
    if denom <= 0 then denom = 1 end
    for i = 1, nv do
        for j = 1, nv do
            local s = 0
            for o = 1, obs do s += (vars[i][o] - means[i]) * (vars[j][o] - means[j]) end
            k += 1
            out[k] = s / denom
        end
    end
    local res = C.fromFlat({ nv, nv }, out, outDType(x))
    if C.Config.IsGradEnabled() and x.requires_grad then
        C.attachBackward(res, { x }, "linalg.cov", function(_self: Tensor, grad: Tensor): {Tensor?}
            local gv = C.flatTable(grad)
            local G = table.create(nv)
            local q = 0
            for i = 1, nv do
                local row = table.create(nv)
                for j = 1, nv do q += 1; row[j] = gv[q] end
                G[i] = row
            end
            return { covBackward(x, vars, nv, obs, means, denom, G, rv) }
        end)
    end
    return res
end

function Linalg.corrcoef(x: Tensor, rowvar: boolean?): Tensor
    C.check(x, "linalg.corrcoef")
    local rv = if rowvar == nil then true else rowvar
    local cov = Linalg.cov(x, rv)
    local rows, m, n = toRows(cov, "linalg.corrcoef")
    local out, _, _ = zerosRows(m, n)
    for i = 1, m do
        for j = 1, n do
            local d = math.sqrt(math.abs(rows[i][i] * rows[j][j]))
            out[i][j] = if d > 0 then rows[i][j] / d else 0
        end
    end
    local res = fromRows(out, m, n, outDType(x))
    if C.Config.IsGradEnabled() and x.requires_grad then
        local vars: {Tensor} = {}
        local obs = 0
        if x.ndim == 1 then
            local vals = C.flatTable(x)
            vars[1] = vals; obs = #vals
        elseif x.ndim == 2 then
            local xr, xm, xn = toRows(x, "linalg.corrcoef")
            if rv then
                for i = 1, xm do vars[i] = xr[i] end
                obs = xn
            else
                for j = 1, xn do
                    local col = table.create(xm)
                    for i = 1, xm do col[i] = xr[i][j] end
                    vars[j] = col
                end
                obs = xm
            end
        else
            error("linalg.corrcoef: input must be 1-D or 2-D")
        end
        local means = table.create(m)
        for i = 1, m do
            local s = 0
            for o = 1, obs do s += vars[i][o] end
            means[i] = s / obs
        end
        local denom = obs - 1
        if denom <= 0 then denom = 1 end
        local dtype = outDType(x)
        C.attachBackward(res, { x }, "linalg.corrcoef", function(_self: Tensor, grad: Tensor): {Tensor?}
            local gv = C.flatTable(grad)
            local G = table.create(m)
            local q = 0
            for i = 1, m do
                local row = table.create(m, 0)
                for j = 1, m do q += 1; row[j] = gv[q] end
                G[i] = row
            end
            local Gcov = table.create(m)
            for i = 1, m do Gcov[i] = table.create(m, 0) end
            for i = 1, m do
                for j = 1, m do
                    local g = G[i][j]
                    if g ~= 0 then
                        local dii, djj = rows[i][i], rows[j][j]
                        local d = math.sqrt(math.abs(dii * djj))
                        if d > 0 then
                            local cij = rows[i][j] / d
                            Gcov[i][j] += g / d
                            if dii > 0 then Gcov[i][i] += g * (-cij / (2 * dii)) end
                            if djj > 0 then Gcov[j][j] += g * (-cij / (2 * djj)) end
                        end
                    end
                end
            end
            return { covBackward(x, vars, m, obs, means, denom, Gcov, rv) }
        end)
    end
    return res
end

function Linalg.nuclear_norm(A: Tensor): Tensor
    return Linalg.matrix_norm(A, "nuc")
end


function Linalg.diag(input: Tensor, diagonal: number?): Tensor
    C.check(input, "linalg.diag")
    local d = diagonal or 0
    assert(d == math.floor(d), "linalg.diag: diagonal must be an integer")
    if input.ndim == 1 then
        return Linalg.diag_embed(input, d)
    elseif input.ndim == 2 then
        local rows, m, n = toRows(input, "linalg.diag")
        local len = if d >= 0 then math.min(m, n - d) else math.min(m + d, n)
        assert(len > 0, "linalg.diag: diagonal out of range")
        local out = table.create(len)
        for i = 1, len do
            local r = i + (if d < 0 then -d else 0)
            local c = i + (if d > 0 then d else 0)
            out[i] = rows[r][c]
        end
        local outT = vectorFrom(out, outDType(input))
        if C.Config.IsGradEnabled() and input.requires_grad then
            local dtype = outDType(input)
            local r0 = if d < 0 then -d else 0
            local c0 = if d > 0 then d else 0
            C.attachBackward(outT, { input }, "linalg.diag", function(_self: Tensor, grad: Tensor): {Tensor?}
                local gv = C.flatTable(grad)
                local vals = table.create(m * n, 0)
                for i = 1, len do
                    vals[(i + r0 - 1) * n + (i + c0)] = gv[i]
                end
                return { C.fromFlat({ m, n }, vals, dtype) }
            end)
        end
        return outT
    end
    error("linalg.diag: expected a 1-D or 2-D tensor")
end

function Linalg.diag_embed(input: Tensor, offset: number?): Tensor
    C.check(input, "linalg.diag_embed")
    local d = offset or 0
    assert(d == math.floor(d), "linalg.diag_embed: offset must be an integer")
    if input.ndim == 1 then
        local vals = C.flatTable(input)
        local len = #vals
        local n = len + math.abs(d)
        local rows, _, _ = zerosRows(n, n)
        for i = 1, len do
            local r = i + (if d < 0 then -d else 0)
            local c = i + (if d > 0 then d else 0)
            rows[r][c] = vals[i]
        end
        local outT = fromRows(rows, n, n, outDType(input))
        if C.Config.IsGradEnabled() and input.requires_grad then
            local dtype = outDType(input)
            local r0 = if d < 0 then -d else 0
            local c0 = if d > 0 then d else 0
            C.attachBackward(outT, { input }, "linalg.diag_embed", function(_self: Tensor, grad: Tensor): {Tensor?}
                local gv = C.flatTable(grad)
                local gx = table.create(len, 0)
                for i = 1, len do
                    gx[i] = gv[(i + r0 - 1) * n + (i + c0)]
                end
                return { C.fromFlat({ len }, gx, dtype) }
            end)
        end
        return outT
    elseif input.ndim == 2 then
        local rowsIn, m, n = toRows(input, "linalg.diag_embed")
        local full = n + math.abs(d)
        local out = table.create(m * full * full)
        local k = 0
        for b = 1, m do
            for r = 1, full do
                for c = 1, full do
                    k += 1
                    out[k] = 0
                end
            end
            for i = 1, n do
                local r = i + (if d < 0 then -d else 0)
                local c = i + (if d > 0 then d else 0)
                out[(b - 1) * full * full + (r - 1) * full + c] = rowsIn[b][i]
            end
        end
        local outT = C.fromFlat({ m, full, full }, out, outDType(input))
        if C.Config.IsGradEnabled() and input.requires_grad then
            local dtype = outDType(input)
            local r0 = if d < 0 then -d else 0
            local c0 = if d > 0 then d else 0
            C.attachBackward(outT, { input }, "linalg.diag_embed", function(_self: Tensor, grad: Tensor): {Tensor?}
                local gv = C.flatTable(grad)
                local gx = table.create(m * n, 0)
                for b = 1, m do
                    local baseOut = (b - 1) * full * full
                    local baseIn = (b - 1) * n
                    for i = 1, n do
                        gx[baseIn + i] = gv[baseOut + (i + r0 - 1) * full + (i + c0)]
                    end
                end
                return { C.fromFlat({ m, n }, gx, dtype) }
            end)
        end
        return outT
    end
    error("linalg.diag_embed: expected a 1-D or 2-D tensor")
end

function Linalg.diagonal(input: Tensor, offset: number?, dim1: number?, dim2: number?): Tensor
    C.check(input, "linalg.diagonal")
    assert(input.ndim == 2, "linalg.diagonal: only 2-D input is supported")
    return Linalg.diag(input, offset)
end

function Linalg.trace(input: Tensor): Tensor
    local v = Linalg.diagonal(input, 0)
    return v:sum()
end

function Linalg.cross(a: Tensor, b: Tensor, dim: number?): Tensor
    C.check(a, "linalg.cross"); C.check(b, "linalg.cross")
    local dd = dim or (if a.ndim == 1 then 1 else a.ndim)
    dd = C.dim(dd, a.ndim, "linalg.cross")
    assert(b.ndim == a.ndim, "linalg.cross: inputs must have the same number of dims")
    assert(a.shape[dd] == 3 and b.shape[dd] == 3, "linalg.cross: dimension must have size 3")
    local shape = C.broadcastShape(a.shape, b.shape)
    local av, bv = C.flatTable(a), C.flatTable(b)
    local aSt, bSt = C.stridesOf(a.shape), C.stridesOf(b.shape)
    local st = C.stridesOf(shape)
    local numel = C.prod(shape)
    local function flatAt(coord: {number}, val: number, targetShape: {number}, strides: {number}): number
        local off = #coord - #targetShape
        local flat = 0
        for d = 1, #targetShape do
            local cd = if d == dd - off then val else coord[off + d]
            if targetShape[d] == 1 then cd = 1 end
            flat += (cd - 1) * strides[d]
        end
        return flat
    end
    local out = table.create(numel)
    for oi = 1, numel do
        local coord = C.coordOf(oi - 1, shape, st)
        local i1 = flatAt(coord, 1, a.shape, aSt)
        local i2 = flatAt(coord, 2, a.shape, aSt)
        local i3 = flatAt(coord, 3, a.shape, aSt)
        local j1 = flatAt(coord, 1, b.shape, bSt)
        local j2 = flatAt(coord, 2, b.shape, bSt)
        local j3 = flatAt(coord, 3, b.shape, bSt)
        local a1, a2, a3 = av[i1 + 1], av[i2 + 1], av[i3 + 1]
        local b1, b2, b3 = bv[j1 + 1], bv[j2 + 1], bv[j3 + 1]
        local k = coord[dd]
        out[oi] = if k == 1 then a2 * b3 - a3 * b2 elseif k == 2 then a3 * b1 - a1 * b3 else a1 * b2 - a2 * b1
    end
    local dtype = C.Promote.Promote(a.dtype, b.dtype)
    local outT = C.fromFlat(shape, out, dtype)
    if C.Config.IsGradEnabled() and (a.requires_grad or b.requires_grad) then
        local dtypeA, dtypeB = outDType(a), outDType(b)
        C.attachBackward(outT, { a, b }, "linalg.cross", function(_self: Tensor, grad: Tensor): {Tensor?}
            local gv = C.flatTable(grad)
            local ga = table.create(a.numel, 0)
            local gb = table.create(b.numel, 0)
            for oi = 1, numel do
                local g = gv[oi]
                local coord = C.coordOf(oi - 1, shape, st)
                local i1 = flatAt(coord, 1, a.shape, aSt)
                local i2 = flatAt(coord, 2, a.shape, aSt)
                local i3 = flatAt(coord, 3, a.shape, aSt)
                local j1 = flatAt(coord, 1, b.shape, bSt)
                local j2 = flatAt(coord, 2, b.shape, bSt)
                local j3 = flatAt(coord, 3, b.shape, bSt)
                local a1, a2, a3 = av[i1 + 1], av[i2 + 1], av[i3 + 1]
                local b1, b2, b3 = bv[j1 + 1], bv[j2 + 1], bv[j3 + 1]
                local k = coord[dd]
                local g1 = if k == 1 then g else 0
                local g2 = if k == 2 then g else 0
                local g3 = if k == 3 then g else 0
                ga[i1 + 1] += -g2 * b3 + g3 * b2
                ga[i2 + 1] += g1 * b3 - g3 * b1
                ga[i3 + 1] += -g1 * b2 + g2 * b1
                gb[j1 + 1] += g2 * a3 - g3 * a2
                gb[j2 + 1] += -g1 * a3 + g3 * a1
                gb[j3 + 1] += g1 * a2 - g2 * a1
            end
            return { C.fromFlat(a.shape, ga, dtypeA), C.fromFlat(b.shape, gb, dtypeB) }
        end)
    end
    return outT
end

function Linalg.multi_dot(tensors: Tensor | {Tensor}): Tensor
    local list = if type(tensors) == "table" and not C.isTensor(tensors) then tensors else { tensors }
    assert(#list >= 2, "linalg.multi_dot: need at least two tensors")
    local result = list[1]
    for i = 2, #list do result = result:matmul(list[i]) end
    return result
end

--////////////////////////////////////////////////////////////////////
-- PyTorch-compatible extras: LDL, _ex variants, Householder product,
-- tensor inverse/solve, vecdot and pinv alias
--////////////////////////////////////////////////////////////////////

local function pivotsTensor(pivots: {number}, n: number): Tensor
    local vals = table.create(n)
    for i = 1, n do vals[i] = pivots[i] end
    return C.fromFlat({ n }, vals, Enums.DType.Int64)
end

-- Symmetric LDL^T with diagonal pivoting. LD packs unit lower L below the
-- diagonal and the diagonal matrix D on the diagonal. pivots[k] is the row and
-- column swapped with k at step k (1-based, like LAPACK). info is the first
-- step whose pivot was zero (0 when the matrix is nonsingular).
local function ldlRows(Ain: MatrixRows, n: number): (MatrixRows, {number}, number)
    local LD = table.create(n)
    for i = 1, n do LD[i] = table.clone(Ain[i]) end
    local pivots = table.create(n)
    for i = 1, n do pivots[i] = i end
    local info = 0
    for k = 1, n do
        local p, best = k, math.abs(LD[k][k])
        for r = k + 1, n do
            local v = math.abs(LD[r][r])
            if v > best then best = v; p = r end
        end
        if p ~= k then
            LD[k], LD[p] = LD[p], LD[k]
            for i = 1, n do
                LD[i][k], LD[i][p] = LD[i][p], LD[i][k]
            end
        end
        pivots[k] = p
        local d = LD[k][k]
        if math.abs(d) <= 1e-300 then
            if info == 0 then info = k end
            LD[k][k] = 0
            for i = k + 1, n do LD[i][k] = 0 end
        else
            for i = k + 1, n do LD[i][k] /= d end
            for i = k + 1, n do
                local lik = LD[i][k]
                if lik ~= 0 then
                    local factor = lik * d
                    local li = LD[i]
                    for j = k + 1, n do
                        li[j] -= factor * LD[j][k]
                    end
                end
            end
        end
    end
    return LD, pivots, info
end

function Linalg.ldl_factor(A: Tensor): (Tensor, Tensor)
    C.refuseGrad("linalg.ldl_factor", A)
    local rows, m, n = toRows(A, "linalg.ldl_factor")
    assert(m == n, "linalg.ldl_factor: input must be square")
    local LD, pivots = ldlRows(rows, n)
    return fromRows(LD, n, n, outDType(A)), pivotsTensor(pivots, n)
end

function Linalg.ldl_factor_ex(A: Tensor, hermitian: boolean?, check_errors: boolean?): (Tensor, Tensor, Tensor)
    C.refuseGrad("linalg.ldl_factor_ex", A)
    if hermitian ~= nil and type(hermitian) ~= "boolean" then
        error("linalg.ldl_factor_ex: hermitian must be true or false", 0)
    end
    if check_errors ~= nil and type(check_errors) ~= "boolean" then
        error("linalg.ldl_factor_ex: check_errors must be true or false", 0)
    end
    local rows, m, n = toRows(A, "linalg.ldl_factor_ex")
    assert(m == n, "linalg.ldl_factor_ex: input must be square")
    local LD, pivots, info = ldlRows(rows, n)
    if check_errors == true and info > 0 then
        error("linalg.ldl_factor_ex: matrix is singular (zero pivot at " .. tostring(info) .. ")", 0)
    end
    return fromRows(LD, n, n, outDType(A)), pivotsTensor(pivots, n), C.scalar(info, Enums.DType.Int32)
end

function Linalg.ldl_solve(LD: Tensor, pivots: Tensor, B: Tensor, ...: number): Tensor
    C.refuseGrad("linalg.ldl_solve", LD, pivots, B)
    local rows, m, n = toRows(LD, "linalg.ldl_solve")
    assert(m == n, "linalg.ldl_solve: LD must be square")
    local piv = readPivots(pivots, n, "linalg.ldl_solve")
    C.check(B, "linalg.ldl_solve")
    local vecIn = B.ndim == 1
    local Br, k
    if vecIn then
        assert(B.shape[1] == n, "linalg.ldl_solve: B length must match LD")
        local vals = C.flatTable(B)
        Br = table.create(n)
        for i = 1, n do Br[i] = { vals[i] } end
        k = 1
    else
        local bm
        Br, bm, k = toRows(B, "linalg.ldl_solve")
        assert(bm == n, "linalg.ldl_solve: B rows must match LD")
    end
    -- Apply the symmetric pivots to B: Y = S B (same order as factorization)
    local Y = table.create(n)
    for i = 1, n do Y[i] = table.clone(Br[i]) end
    for i = 1, n do
        local p = piv[i]
        if p ~= i then Y[i], Y[p] = Y[p], Y[i] end
    end
    -- Forward solve L Z = S B (unit lower)
    for i = 1, n do
        local yi = Y[i]
        for j = 1, i - 1 do
            local lij = rows[i][j]
            if lij ~= 0 then
                local yj = Y[j]
                for c = 1, k do yi[c] -= lij * yj[c] end
            end
        end
    end
    -- Divide by D
    for i = 1, n do
        local d = rows[i][i]
        if d ~= 0 then
            local yi = Y[i]
            for c = 1, k do yi[c] /= d end
        end
    end
    -- Back solve L^T X = D^{-1} Z
    local X = table.create(n)
    for i = 1, n do X[i] = table.create(k, 0) end
    for i = n, 1, -1 do
        local yi = Y[i]
        for c = 1, k do
            local s = yi[c]
            for j = i + 1, n do s -= rows[j][i] * X[j][c] end
            X[i][c] = s
        end
    end
    -- Undo the swaps in reverse order: X = S^T Y
    for i = n, 1, -1 do
        local p = piv[i]
        if p ~= i then X[i], X[p] = X[p], X[i] end
    end
    if vecIn then
        local vals = table.create(n)
        for i = 1, n do vals[i] = X[i][1] end
        return vectorFrom(vals, outDType(B))
    end
    return fromRows(X, n, k, outDType(B))
end

local function luRowsNoPivot(Ain: MatrixRows, n: number): (MatrixRows, {number}, number)
    local LU, _, _ = copyRows(Ain, n, n)
    local pivots = table.create(n)
    for i = 1, n do pivots[i] = i end
    local info = 0
    for k = 1, n do
        local piv = LU[k][k]
        if piv == 0 then
            if info == 0 then info = k end
        else
            for r = k + 1, n do
                local factor = LU[r][k] / piv
                LU[r][k] = factor
                if factor ~= 0 then
                    for j = k + 1, n do LU[r][j] -= factor * LU[k][j] end
                end
            end
        end
    end
    return LU, pivots, info
end

function Linalg.lu_factor_ex(A: Tensor, pivot: boolean?, check_errors: boolean?): (Tensor, Tensor, Tensor)
    C.refuseGrad("linalg.lu_factor_ex", A)
    if pivot ~= nil and type(pivot) ~= "boolean" then
        error("linalg.lu_factor_ex: pivot must be true or false", 0)
    end
    if check_errors ~= nil and type(check_errors) ~= "boolean" then
        error("linalg.lu_factor_ex: check_errors must be true or false", 0)
    end
    local rows, m, n = toRows(A, "linalg.lu_factor_ex")
    assert(m == n, "linalg.lu_factor_ex: input must be square")
    local LU, pivots, info
    if pivot == false then
        LU, pivots, info = luRowsNoPivot(rows, n)
    else
        LU, pivots = luRows(rows, n)
        info = 0
        for i = 1, n do
            if LU[i][i] == 0 then info = i; break end
        end
    end
    if check_errors == true and info > 0 then
        error("linalg.lu_factor_ex: matrix is singular (zero pivot at " .. tostring(info) .. ")", 0)
    end
    return fromRows(LU, n, n, outDType(A)), pivotsTensor(pivots, n), C.scalar(info, Enums.DType.Int32)
end

function Linalg.householder_product(A: Tensor, tau: Tensor): Tensor
    C.refuseGrad("linalg.householder_product", A, tau)
    local rows, m, n = toRows(A, "linalg.householder_product")
    C.check(tau, "linalg.householder_product")
    assert(m >= n, "linalg.householder_product: expected A to have at least as many rows as columns")
    local tv = C.flatTable(tau)
    local k = #tv
    assert(k >= 1 and k <= n, "linalg.householder_product: tau length must be in 1..n")
    local Q, _, _ = identityRows(m)
    for j = 1, k do
        local v = table.create(m, 0)
        v[j] = 1
        for i = j + 1, m do v[i] = rows[i][j] end
        local tj = tv[j]
        if tj ~= 0 then
            -- Q <- Q H_j with H_j = I - tau_j v v^T; right multiply so the
            -- product comes out as H_1 H_2 ... H_k.
            for i = 1, m do
                local qi = Q[i]
                local s = 0
                for c = j, m do s += qi[c] * v[c] end
                local f = tj * s
                if f ~= 0 then
                    for c = j, m do qi[c] -= f * v[c] end
                end
            end
        end
    end
    local out = table.create(m)
    for i = 1, m do
        local row = table.create(n)
        for c = 1, n do row[c] = Q[i][c] end
        out[i] = row
    end
    return fromRows(out, m, n, outDType(A))
end

function Linalg.cholesky_ex(A: Tensor, upper: boolean?, check_errors: boolean?): (Tensor, Tensor)
    if upper ~= nil and type(upper) ~= "boolean" then
        error("linalg.cholesky_ex: upper must be true or false", 0)
    end
    if check_errors ~= nil and type(check_errors) ~= "boolean" then
        error("linalg.cholesky_ex: check_errors must be true or false", 0)
    end
    local rows, m, n = toRows(A, "linalg.cholesky_ex")
    assert(m == n, "linalg.cholesky_ex: input must be square")
    local ok, out = pcall(Linalg.cholesky, A, upper)
    if ok then
        return out, C.scalar(0, Enums.DType.Int32)
    end
    if not string.find(tostring(out), "not positive definite", 1, true) then
        error(out, 0)
    end
    if check_errors == true then
        error(out, 0)
    end
    local Z = zerosRows(n, n)
    return fromRows(Z, n, n, outDType(A)), C.scalar(1, Enums.DType.Int32)
end

function Linalg.inv_ex(A: Tensor, check_errors: boolean?): (Tensor, Tensor)
    if check_errors ~= nil and type(check_errors) ~= "boolean" then
        error("linalg.inv_ex: check_errors must be true or false", 0)
    end
    local rows, m, n = toRows(A, "linalg.inv_ex")
    assert(m == n, "linalg.inv_ex: input must be square")
    local ok, out = pcall(Linalg.inverse, A)
    if ok then
        return out, C.scalar(0, Enums.DType.Int32)
    end
    if not string.find(tostring(out), "singular", 1, true) or check_errors == true then
        error(out, 0)
    end
    local Z = zerosRows(n, n)
    return fromRows(Z, n, n, outDType(A)), C.scalar(1, Enums.DType.Int32)
end

function Linalg.solve_ex(A: Tensor, B: Tensor, left: boolean?, check_errors: boolean?): (Tensor, Tensor)
    if left ~= nil and type(left) ~= "boolean" then
        error("linalg.solve_ex: left must be true or false", 0)
    end
    if check_errors ~= nil and type(check_errors) ~= "boolean" then
        error("linalg.solve_ex: check_errors must be true or false", 0)
    end
    local rows, m, n = toRows(A, "linalg.solve_ex")
    assert(m == n, "linalg.solve_ex: A must be square")
    C.check(B, "linalg.solve_ex")
    local ok, out = pcall(Linalg.solve, A, B, left)
    if ok then
        return out, C.scalar(0, Enums.DType.Int32)
    end
    if not string.find(tostring(out), "singular", 1, true) or check_errors == true then
        error(out, 0)
    end
    local shape = table.clone(B.shape)
    shape[1] = n
    local vals = table.create(C.prod(shape), 0)
    return C.fromFlat(shape, vals, outDType(B)), C.scalar(1, Enums.DType.Int32)
end

function Linalg.tensorinv(A: Tensor, ind: number?): Tensor
    C.refuseGrad("linalg.tensorinv", A)
    C.check(A, "linalg.tensorinv")
    local d = ind or 2
    assert(type(d) == "number" and d >= 1 and d % 1 == 0, "linalg.tensorinv: ind must be a positive integer")
    local nd = A.ndim
    assert(d <= nd, "linalg.tensorinv: ind must be <= A.ndim")
    local shape = A.shape
    local P, Q = 1, 1
    for i = 1, d do P *= shape[i] end
    for i = d + 1, nd do Q *= shape[i] end
    assert(P == Q, "linalg.tensorinv: A must be square in its first ind dimensions")
    local mat = C.fromFlat({ P, Q }, C.flatTable(A), outDType(A))
    local inv = Linalg.inverse(mat)
    local outShape = {}
    for i = d + 1, nd do outShape[#outShape + 1] = shape[i] end
    for i = 1, d do outShape[#outShape + 1] = shape[i] end
    return inv:reshape(outShape)
end

function Linalg.tensorsolve(A: Tensor, B: Tensor, dims: DimArg?): Tensor
    C.refuseGrad("linalg.tensorsolve", A, B)
    C.check(A, "linalg.tensorsolve")
    C.check(B, "linalg.tensorsolve")
    local work = A
    if dims ~= nil then
        assert(type(dims) == "table" and #dims >= 1, "linalg.tensorsolve: dims must be a non-empty table")
        local nd = A.ndim
        local used = {}
        local inDims = {}
        for i = 1, #dims do
            local d = dims[i]
            assert(type(d) == "number" and d % 1 == 0, "linalg.tensorsolve: dims entries must be integers")
            if d < 0 then d += nd end
            assert(d >= 1 and d <= nd, "linalg.tensorsolve: dim out of range")
            assert(not used[d], "linalg.tensorsolve: duplicate dim in dims")
            used[d] = true
            inDims[i] = d
        end
        local perm = {}
        for i = 1, nd do if not used[i] then perm[#perm + 1] = i end end
        for i = 1, #inDims do perm[#perm + 1] = inDims[i] end
        work = A:permute(perm)
    end
    local shape = work.shape
    local nb = B.ndim
    assert(nb >= 1 and nb < #shape, "linalg.tensorsolve: B.ndim must be in 1..A.ndim - 1")
    local n = 1
    for i = 1, nb do n *= shape[i] end
    local rest = 1
    for i = nb + 1, #shape do rest *= shape[i] end
    assert(n == rest, string.format("linalg.tensorsolve: A must be square: products are %d and %d", n, rest))
    assert(B.numel == n, "linalg.tensorsolve: B must have prod(A.shape[:B.ndim]) elements")
    local mat = C.fromFlat({ n, n }, C.flatTable(work), outDType(work))
    local rhs = C.fromFlat({ n, 1 }, C.flatTable(B), outDType(B))
    local sol = Linalg.solve(mat, rhs)
    local outShape = {}
    for i = nb + 1, #shape do outShape[#outShape + 1] = shape[i] end
    return sol:reshape(outShape)
end

function Linalg.vecdot(x: Tensor, y: Tensor, dim: number?): Tensor
    C.check(x, "linalg.vecdot")
    C.check(y, "linalg.vecdot")
    assert(x.ndim >= 1 and y.ndim >= 1, "linalg.vecdot: inputs must have at least one dimension")
    local dtype = C.Promote.Promote(x.dtype, y.dtype)
    local a = C.cast(x, dtype)
    local b = C.cast(y, dtype)
    local nd = math.max(a.ndim, b.ndim)
    local function pad(t: Tensor): Tensor
        if t.ndim == nd then return t end
        local shape = {}
        for _ = 1, nd - t.ndim do shape[#shape + 1] = 1 end
        for i = 1, t.ndim do shape[#shape + 1] = t.shape[i] end
        return t:reshape(shape)
    end
    a, b = pad(a), pad(b)
    local d: number
    if dim == nil then
        d = nd
    else
        d = dim
        if d < 0 then d += nd + 1 end
        assert(type(dim) == "number" and d >= 1 and d <= nd and d % 1 == 0,
            string.format("linalg.vecdot: dim %s out of range for ndim %d", tostring(dim), nd))
    end
    local sum = a:mul(b):sum(d)
    if nd == 1 and sum.ndim == 1 and sum.numel == 1 then
        return sum:reshape({})
    end
    return sum
end

Linalg.pinv = Linalg.pinverse
Linalg.inv = Linalg.inverse

return Linalg
