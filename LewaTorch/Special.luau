--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Special  torch.special-compatible scalar math on Tensor
--
-- All functions accept a Tensor and return a Tensor of the same shape and
-- dtype (elementwise through Tensor:map, with analytic derivatives where
-- they are cheap). Values are numerical approximations accurate enough for
-- training and tests: erf uses the Abramowitz-Stegun 7.1.26 formula
-- (|error| < 1.5e-7), lgamma uses Lanczos, digamma/polygamma use recurrence
-- plus asymptotic series.
--////////////////////////////////////////////////////////////////////
local C = require(script.Parent.ExtraCommon)
local Types = C.Types
type Tensor = Types.Tensor
local Special = {}

local PI = math.pi
local SQRT_PI = math.sqrt(PI)
local SQRT_2PI = math.sqrt(2 * PI)

local function clamp1(x: number, lo: number, hi: number): number
    if x < lo then return lo end
    if x > hi then return hi end
    return x
end

local function erf_scalar(x: number): number
    local sign = if x < 0 then -1 else 1
    local ax = math.abs(x)
    if ax >= 6 then return sign end
    local t = 1 / (1 + 0.3275911 * ax)
    local y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * math.exp(-ax * ax)
    return sign * y
end

local function erfc_scalar(x: number): number
    if x < 0 then return 1 + erf_scalar(-x) end
    if x > 6 then
        -- asymptotic tail; avoids cancellation in 1 - erf(x)
        local inv = 1 / (x * x)
        local series = 1 - 0.5 * inv + 0.75 * inv * inv - 1.875 * inv * inv * inv
        return math.exp(-x * x) / (x * SQRT_PI) * series
    end
    return 1 - erf_scalar(x)
end

local function erfinv_scalar(y: number): number
    assert(y >= -1 and y <= 1, "special.erfinv: input must be in [-1, 1], got " .. tostring(y))
    if y == 0 then return 0 end
    if y == 1 then return math.huge end
    if y == -1 then return -math.huge end
    -- Winitzki initial estimate
    local a = 0.147
    local ln = math.log(1 - y * y)
    local term = 2 / (PI * a) + ln / 2
    local x = math.sqrt(math.sqrt(term * term - ln / a) - term)
    if y < 0 then x = -x end
    -- two Newton refinements
    for _ = 1, 2 do
        local err = erf_scalar(x) - y
        local deriv = 2 / SQRT_PI * math.exp(-x * x)
        x -= err / deriv
    end
    return x
end

local LANCZOS_G = 7
local LANCZOS_C = {
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
}
local function lgamma_scalar(x: number): number
    if x < 0.5 then
        -- reflection: Gamma(x) Gamma(1-x) = pi / sin(pi x)
        local s = math.abs(math.sin(PI * x))
        assert(s > 0, "special.lgamma: pole at non-positive integer")
        return math.log(PI / s) - lgamma_scalar(1 - x)
    end
    x -= 1
    local a = LANCZOS_C[1]
    for i = 2, #LANCZOS_C do a += LANCZOS_C[i] / (x + i - 1) end
    local t = x + LANCZOS_G + 0.5
    return 0.5 * math.log(2 * PI) + (x + 0.5) * math.log(t) - t + math.log(a)
end

local function digamma_scalar(x: number): number
    if x <= 0 and x % 1 == 0 then error("special.digamma: pole at non-positive integer") end
    if x < 0 then
        -- reflection: psi(1-x) - psi(x) = pi cot(pi x)
        return digamma_scalar(1 - x) - PI / math.tan(PI * x)
    end
    local result = 0
    while x < 8 do
        result -= 1 / x
        x += 1
    end
    local inv = 1 / x
    local inv2 = inv * inv
    result += math.log(x) - 0.5 * inv - inv2 * (1 / 12 - inv2 * (1 / 120 - inv2 * (1 / 252 - inv2 / 240)))
    return result
end

local function polygamma_scalar(n: number, x: number): number
    assert(n >= 0 and n % 1 == 0, "special.polygamma: n must be a non-negative integer")
    if n == 0 then return digamma_scalar(x) end
    if x <= 0 and x % 1 == 0 then error("special.polygamma: pole at non-positive integer") end
    if x < 0 then error("special.polygamma: reflection for negative x is not implemented") end
    -- recurrence: psi^(n)(x) = psi^(n)(x+1) + (-1)^n * n! / x^(n+1)
    local shift = 0
    while x < 8 do
        local sign = if n % 2 == 1 then 1 else -1
        local fact = 1
        for k = 2, n do fact *= k end
        shift += sign * fact / (x ^ (n + 1))
        x += 1
    end
    -- asymptotic series: (-1)^(n+1) * [ (n-1)!/x^n + n!/(2 x^(n+1)) + sum B_2k/(2k)! * (n+2k-1)!/x^(n+2k) ]
    local factN = 1
    for k = 2, n do factN *= k end
    local factNm1 = if n >= 1 then factN / n else 1
    local sign = if n % 2 == 1 then 1 else -1
    local xp = x ^ n
    local sum = factNm1 / xp + (factN / 2) / (xp * x)
    -- Bernoulli numbers B2=1/6, B4=-1/30, B6=1/42, B8=-1/30, B10=5/66
    local bern = { 1 / 6, -1 / 30, 1 / 42, -1 / 30, 5 / 66 }
    local fact2k = 1 -- (2k)!
    local rising = factN -- (n)!
    local denom = xp * x -- x^(n+1)
    for k = 1, #bern do
        fact2k *= (2 * k - 1) * (2 * k)
        if k == 1 then
            rising *= (n + 1)
            denom *= x
        else
            rising *= (n + 2 * k - 2) * (n + 2 * k - 1)
            denom *= x * x
        end
        sum += bern[k] / fact2k * rising / denom
    end
    return sign * (sum + shift * sign)
end

local function i0_scalar(x: number): number
    local ax = math.abs(x)
    if ax >= 20 then
        return math.exp(ax) / math.sqrt(2 * PI * ax) * (1 + 1 / (8 * ax) + 9 / (128 * ax * ax))
    end
    local sum = 1
    local term = 1
    local half = x * x / 4
    for k = 1, 50 do
        term *= half / (k * k)
        sum += term
        if math.abs(term) < 1e-16 * math.abs(sum) then break end
    end
    return sum
end

local function i1_scalar(x: number): number
    local ax = math.abs(x)
    local sign = if x < 0 then -1 else 1
    if ax >= 20 then
        return sign * math.exp(ax) / math.sqrt(2 * PI * ax) * (1 - 3 / (8 * ax) - 15 / (128 * ax * ax))
    end
    local sum = x / 2
    local term = x / 2
    local half = x * x / 4
    for k = 1, 50 do
        term *= half / (k * (k + 1))
        sum += term
        if math.abs(term) < 1e-16 * math.abs(sum) then break end
    end
    return sum
end

local function sinc_scalar(x: number): number
    if x == 0 then return 1 end
    local px = PI * x
    return math.sin(px) / px
end

local function log1p_scalar(x: number): number
    if math.abs(x) < 1e-4 then
        return x - x * x / 2 + x * x * x / 3 - x * x * x * x / 4
    end
    return math.log(1 + x)
end

local function logit_scalar(x: number, eps: number?): number
    local e = eps or 0
    if e > 0 then x = clamp1(x, e, 1 - e) end
    if x <= 0 then return -math.huge end
    if x >= 1 then return math.huge end
    return math.log(x / (1 - x))
end

-- wrap a scalar function as a tensor->tensor function, with optional scalar derivative
local function wrap(fn: (number) -> number, dfn: ((number) -> number)?): (Tensor) -> Tensor
    return function(x: Tensor): Tensor
        return C.unary(x, fn, dfn)
    end
end

Special.erf = wrap(erf_scalar, function(x) return 2 / SQRT_PI * math.exp(-x * x) end)
Special.erfc = wrap(erfc_scalar, function(x) return -2 / SQRT_PI * math.exp(-x * x) end)
Special.erfinv = wrap(erfinv_scalar, function(y)
    local x = erfinv_scalar(clamp1(y, -0.999999999, 0.999999999))
    return SQRT_PI / 2 * math.exp(x * x)
end)
Special.lgamma = wrap(lgamma_scalar, digamma_scalar)
Special.gammaln = Special.lgamma
Special.digamma = wrap(digamma_scalar, function(x) return polygamma_scalar(1, x) end)
Special.psi = Special.digamma
Special.polygamma = function(n: number, x: Tensor): Tensor
    assert(n >= 0 and n % 1 == 0, "special.polygamma: n must be a non-negative integer")
    return C.unary(x, function(v) return polygamma_scalar(n, v) end, function(v) return polygamma_scalar(n + 1, v) end)
end
Special.i0 = wrap(i0_scalar, i1_scalar)
Special.i1 = wrap(i1_scalar, function(x)
    if x == 0 then return 0.5 end
    return i0_scalar(x) - i1_scalar(x) / x
end)
Special.sinc = wrap(sinc_scalar, function(x)
    if x == 0 then return 0 end
    local px = PI * x
    return (px * math.cos(px) - math.sin(px)) / (px * x)
end)
Special.logit = function(x: Tensor, eps: number?): Tensor
    local e = eps
    return C.unary(x, function(v) return logit_scalar(v, e) end, function(v)
        local lo = if e ~= nil then e else 0
        local hi = if e ~= nil then 1 - e else 1
        if v <= lo or v >= hi then return 0 end
        return 1 / (v * (1 - v))
    end)
end
Special.expit = function(x: Tensor): Tensor
    return x:map(function(v)
        if v >= 0 then return 1 / (1 + math.exp(-v)) end
        local e = math.exp(v)
        return e / (1 + e)
    end, function(v)
        local s
        if v >= 0 then s = 1 / (1 + math.exp(-v)) else local e = math.exp(v); s = e / (1 + e) end
        return s * (1 - s)
    end)
end
Special.xlogy = function(x: Tensor, y: Tensor): Tensor
    if type(y) == "number" then
        C.check(x, "special.xlogy")
        return C.unary(x, function(v)
            if v == 0 then return 0 end
            assert(y > 0, "special.xlogy: y must be > 0 when x ~= 0")
            return v * math.log(y)
        end, function(v)
            if v == 0 then return 0 end
            assert(y > 0, "special.xlogy: y must be > 0 when x ~= 0")
            return math.log(y)
        end)
    end
    return C.binary(x, y, function(a, b)
        if a == 0 then return 0 end
        assert(b > 0, "special.xlogy: y must be > 0 when x ~= 0")
        return a * math.log(b)
    end)
end
Special.entr = wrap(function(x)
    if x > 0 then return -x * math.log(x) end
    if x == 0 then return 0 end
    return -math.huge
end, function(x) if x > 0 then return -(math.log(x) + 1) end return 0 end)
Special.ndtr = wrap(function(x) return 0.5 * erfc_scalar(-x / math.sqrt(2)) end,
    function(x) return math.exp(-0.5 * x * x) / math.sqrt(2 * PI) end)
Special.ndtri = wrap(function(p)
    if p < 0 or p > 1 or p ~= p then return 0 / 0 end
    if p == 0 then return -math.huge end
    if p == 1 then return math.huge end
    return math.sqrt(2) * erfinv_scalar(2 * p - 1)
end, function(p)
    local x = Special.ndtri(C.scalar(p)):item()
    return math.sqrt(2 * PI) * math.exp(0.5 * x * x)
end)
Special.softplus = function(x: Tensor, beta: number?, threshold: number?): Tensor
    local b = beta or 1
    local th = threshold or 20
    return C.unary(x, function(v)
        local bv = b * v
        if bv > th then return v end
        return math.log(1 + math.exp(bv)) / b
    end, function(v)
        local bv = b * v
        if bv > th then return 1 end
        local e = math.exp(bv)
        return e / (1 + e)
    end)
end
Special.erfcx = wrap(function(x)
    local ex = math.exp(x * x)
    if x >= 0 then return ex * erfc_scalar(x) end
    return ex * (2 - erfc_scalar(-x))
end, function(x)
    local ex = math.exp(x * x)
    local f = if x >= 0 then ex * erfc_scalar(x) else ex * (2 - erfc_scalar(-x))
    return 2 * x * f - 2 / SQRT_PI
end)
Special.log_ndtr = wrap(function(x)
    local p = 0.5 * erfc_scalar(-x / math.sqrt(2))
    if p <= 0 then return -math.huge end
    return math.log(p)
end, function(x)
    local p = 0.5 * erfc_scalar(-x / math.sqrt(2))
    return math.exp(-0.5 * x * x) / (SQRT_2PI * p)
end)
Special.xlog1py = function(x: Tensor, y: Tensor): Tensor
    return C.binary(x, y, function(a, b)
        if a == 0 then return 0 end
        assert(b > -1, "special.xlog1py: y must be > -1 when x ~= 0")
        return a * log1p_scalar(b)
    end)
end
local function zeta_scalar(s: number): number
    assert(s > 1, "special.zeta: only real s > 1 is supported")
    local n = 20
    local total = 0
    for k = 1, n - 1 do total += k ^ (-s) end
    total += n ^ (1 - s) / (s - 1) + 0.5 * n ^ (-s)
    total += (s / 12) * n ^ (-s - 1) - (s * (s + 1) * (s + 2) / 720) * n ^ (-s - 3)
    total += (s * (s + 1) * (s + 2) * (s + 3) * (s + 4) / 30240) * n ^ (-s - 5)
    return total
end
local function zeta_derivative(s: number): number
    assert(s > 1, "special.zeta: only real s > 1 is supported")
    local n = 20
    local total = 0
    for k = 1, n - 1 do total -= math.log(k) * k ^ (-s) end
    local ln = math.log(n)
    total += n ^ (1 - s) * (-ln / (s - 1) - 1 / ((s - 1) * (s - 1)))
    local ns = n ^ (-s)
    total -= 0.5 * ln * ns
    local ns1 = n ^ (-s - 1)
    total += (1 / 12) * ns1 - (s / 12) * ln * ns1
    local q = s * (s + 1) * (s + 2)
    local qp = 3 * s * s + 6 * s + 2
    local ns3 = n ^ (-s - 3)
    total -= (qp / 720) * ns3 - (q / 720) * ln * ns3
    local q5 = q * (s + 3) * (s + 4)
    local q5p = qp * (s + 3) * (s + 4) + q * (s + 4) + q * (s + 3)
    local ns5 = n ^ (-s - 5)
    total += (q5p / 30240) * ns5 - (q5 / 30240) * ln * ns5
    return total
end
Special.zeta = wrap(zeta_scalar, zeta_derivative)
Special.log1p = function(x: Tensor): Tensor return x:log1p() end
Special.expm1 = function(x: Tensor): Tensor
    return C.unary(x, function(v) return math.exp(v) - 1 end, function(v) return math.exp(v) end)
end

--////////////////////////////////////////////////////////////////////
-- Bessel, Airy, incomplete gamma/beta and multivariate gamma
--
-- The Bessel functions use the series for small arguments and the
-- Hankel asymptotic expansion for large arguments (relative error
-- below 1e-8 for moderate arguments). The Airy function uses its
-- entire power series up to |x| <= 10. Incomplete gamma uses the
-- series / continued-fraction pair, and the incomplete beta uses the
-- standard continued fraction (Numerical Recipes form).
--////////////////////////////////////////////////////////////////////

local BESSEL_GAMMA = 0.5772156649015329
local FPMIN = 1e-300

local function besselAsymCoeffs(nu: number, count: number): {number}
    local a = { 1.0 }
    for k = 1, count do
        local num = 4 * nu * nu - (2 * k - 1) * (2 * k - 1)
        a[k + 1] = a[k] * num / (k * 8)
    end
    return a
end

local J_ASYM = { besselAsymCoeffs(0, 12), besselAsymCoeffs(1, 12) }
local K_ASYM = { besselAsymCoeffs(0, 12), besselAsymCoeffs(1, 12) }

local function besselJ(nu: number, x: number): number
    local ax = math.abs(x)
    if ax < 8 then
        local half = x * x / 4
        local term = if nu == 0 then 1 else x / 2
        local sum = term
        for k = 1, 120 do
            term *= -half / (k * (k + nu))
            sum += term
            if k > 4 and math.abs(term) < 1e-17 * math.abs(sum) then break end
        end
        return sum
    end
    local a = J_ASYM[nu + 1]
    local omega = ax - nu * PI / 2 - PI / 4
    local z = 1 / ax
    local zp = 1
    local p, q = 0, 0
    for k = 0, #a - 1 do
        local c = a[k + 1] * zp
        if k % 2 == 0 then
            if (k // 2) % 2 == 0 then p += c else p -= c end
        else
            if ((k - 1) // 2) % 2 == 0 then q += c else q -= c end
        end
        zp *= z
    end
    local ans = math.sqrt(2 / (PI * ax)) * (math.cos(omega) * p - math.sin(omega) * q)
    if nu == 1 and x < 0 then ans = -ans end
    return ans
end

local function besselJ0(x: number): number return besselJ(0, x) end
local function besselJ1(x: number): number return besselJ(1, x) end

local function besselY0(x: number): number
    assert(x > 0, "special.bessel_y0: input must be > 0, got " .. tostring(x))
    if x < 8 then
        local y = x * x
        local a1 = -2957821389.0 + y * (7062834065.0 + y * (-512359803.6 + y * (10879881.29 + y * (-86327.92757 + y * 304.2282304))))
        local a2 = 40076544269.0 + y * (745249964.8 + y * (7189466.438 + y * (47447.26470 + y * (226.1030244 + y))))
        return a1 / a2 + 0.636619772 * besselJ0(x) * math.log(x)
    end
    local z = 8 / x
    local y = z * z
    local xx = x - 0.785398164
    return math.sqrt(0.636619772 / x) * (
        math.sin(xx) * (1.0 - 0.1098628627e-2 * y + 0.2734510407e-4 * y * y - 0.2073370639e-5 * y ^ 3 + 0.2093887211e-6 * y ^ 4)
        + z * math.cos(xx) * (-0.1562499995e-1 + 0.1430488765e-3 * y - 0.6911147651e-5 * y * y + 0.7621095161e-6 * y ^ 3 - 0.934945152e-7 * y ^ 4))
end

local function besselY1(x: number): number
    assert(x > 0, "special.bessel_y1: input must be > 0, got " .. tostring(x))
    if x < 8 then
        local y = x * x
        local a1 = x * (-0.4900604943e13 + y * (0.1275274390e13 + y * (-0.5153438139e11 + y * (0.7349264551e9 + y * (-0.4237922726e7 + y * 0.8511937935e4)))))
        local a2 = 0.2499580570e14 + y * (0.4244419664e12 + y * (0.3733650367e10 + y * (0.2245904002e8 + y * (0.1020426050e6 + y * (0.3549632885e3 + y)))))
        return a1 / a2 + 0.636619772 * (besselJ1(x) * math.log(x) - 1.0 / x)
    end
    local z = 8 / x
    local y = z * z
    local xx = x - 2.356194491
    return math.sqrt(0.636619772 / x) * (
        math.sin(xx) * (1.0 + 0.183105e-2 * y - 0.3516396496e-4 * y * y + 0.2457520174e-5 * y ^ 3 - 0.240337019e-6 * y ^ 4)
        + z * math.cos(xx) * (0.04687499995 - 0.2002690873e-3 * y + 0.8449199096e-5 * y * y - 0.88228987e-6 * y ^ 3 + 0.105787412e-6 * y ^ 4))
end

local function besselKBase(nu: number, x: number, scaled: boolean): number
    assert(x > 0, "special: modified Bessel K requires input > 0, got " .. tostring(x))
    if x < 8 then
        local L = math.log(x / 2) + BESSEL_GAMMA
        local half = x * x / 4
        local a = 1.0
        local H = 0.0
        local s0, s1 = 0.0, 0.0
        for k = 1, 200 do
            a *= half / (k * k)
            H += 1 / k
            local term = H * a
            s0 += term
            s1 += k * term
            if k > 4 and math.abs(k * term) < 1e-17 * math.max(1, math.abs(s1)) then break end
        end
        local val
        if nu == 0 then
            val = -L * i0_scalar(x) + s0
        else
            val = i0_scalar(x) / x + L * i1_scalar(x) - (2 / x) * s1
        end
        if scaled then return math.exp(x) * val end
        return val
    end
    local a = K_ASYM[nu + 1]
    local z = 1 / x
    local zp = 1
    local s = 0
    for k = 0, #a - 1 do
        s += a[k + 1] * zp
        zp *= z
    end
    local val = math.sqrt(PI / (2 * x)) * s
    if not scaled then val *= math.exp(-x) end
    return val
end

local function besselK0(x: number): number return besselKBase(0, x, false) end
local function besselK1(x: number): number return besselKBase(1, x, false) end
local function besselK0e(x: number): number
    if x == 0 then return math.huge end
    return besselKBase(0, x, true)
end
local function besselK1e(x: number): number
    if x == 0 then return math.huge end
    return besselKBase(1, x, true)
end

local function i0eScalar(x: number): number
    return math.exp(-math.abs(x)) * i0_scalar(x)
end
local function i1eScalar(x: number): number
    return math.exp(-math.abs(x)) * i1_scalar(x)
end

local function sphericalJ0Scalar(x: number): number
    if x == 0 then return 1 end
    return math.sin(x) / x
end

local AIRY_COEFFS: {number} = {}
AIRY_COEFFS[1] = 0.35502805388781723926
AIRY_COEFFS[2] = -0.258819403792806798405
AIRY_COEFFS[3] = 0.0
for m = 3, 160 do
    AIRY_COEFFS[m + 1] = AIRY_COEFFS[m - 2] / (m * (m - 1))
end

local function airyAiScalar(x: number): number
    if x > 10 then
        local xi = (2 / 3) * x * math.sqrt(x)
        local inv = 1 / xi
        local ser = 1 - (5 / 72) * inv + (385 / 10368) * inv * inv - (85085 / 2239488) * inv * inv * inv
        return (1 / (2 * math.sqrt(PI))) * x ^ -0.25 * math.exp(-xi) * ser
    end
    if x < -10 then
        local ax = -x
        local xi = (2 / 3) * ax * math.sqrt(ax)
        return (1 / math.sqrt(PI)) * ax ^ -0.25 * math.sin(xi + PI / 4)
    end
    local s = 0.0
    local xp = 1.0
    for m = 0, 160 do
        s += AIRY_COEFFS[m + 1] * xp
        xp *= x
    end
    return s
end

local function gammaSeries(a: number, x: number): number
    local ap = a
    local sum = 1 / a
    local del = sum
    for _ = 1, 1000 do
        ap += 1
        del *= x / ap
        sum += del
        if math.abs(del) < math.abs(sum) * 1e-16 then break end
    end
    return sum * math.exp(-x + a * math.log(x) - lgamma_scalar(a))
end

local function gammaCF(a: number, x: number): number
    local b = x + 1 - a
    local c = 1 / FPMIN
    local d = 1 / b
    local h = d
    for i = 1, 1000 do
        local an = -i * (i - a)
        b += 2
        d = an * d + b
        if math.abs(d) < FPMIN then d = FPMIN end
        c = b + an / c
        if math.abs(c) < FPMIN then c = FPMIN end
        d = 1 / d
        local del = d * c
        h *= del
        if math.abs(del - 1) < 1e-16 then break end
    end
    return math.exp(-x + a * math.log(x) - lgamma_scalar(a)) * h
end

local function gammaincScalar(a: number, x: number): number
    assert(a > 0, "special.gammainc: input a must be > 0, got " .. tostring(a))
    assert(x >= 0, "special.gammainc: input x must be >= 0, got " .. tostring(x))
    if x == 0 then return 0 end
    if x < a + 1 then return gammaSeries(a, x) end
    return 1 - gammaCF(a, x)
end

local function gammainccScalar(a: number, x: number): number
    assert(a > 0, "special.gammaincc: input a must be > 0, got " .. tostring(a))
    assert(x >= 0, "special.gammaincc: input x must be >= 0, got " .. tostring(x))
    if x == 0 then return 1 end
    if x < a + 1 then return 1 - gammaSeries(a, x) end
    return gammaCF(a, x)
end

local function gammaincinvScalar(a: number, p: number): number
    assert(a > 0, "special.gammaincinv: input a must be > 0, got " .. tostring(a))
    assert(p == p and p >= 0 and p <= 1, "special.gammaincinv: input p must be in [0, 1], got " .. tostring(p))
    if p == 0 then return 0 end
    if p == 1 then return math.huge end
    local lo, hi = 0, math.max(a, 1)
    for _ = 1, 200 do
        if gammaincScalar(a, hi) >= p then break end
        hi *= 2
    end
    for _ = 1, 100 do
        local mid = (lo + hi) / 2
        if gammaincScalar(a, mid) < p then lo = mid else hi = mid end
        if hi - lo <= 1e-15 * math.max(1, hi) then break end
    end
    return (lo + hi) / 2
end

local function gammainccinvScalar(a: number, q: number): number
    assert(a > 0, "special.gammainccinv: input a must be > 0, got " .. tostring(a))
    assert(q == q and q >= 0 and q <= 1, "special.gammainccinv: input q must be in [0, 1], got " .. tostring(q))
    if q == 0 then return math.huge end
    if q == 1 then return 0 end
    local lo, hi = 0, math.max(a, 1)
    for _ = 1, 200 do
        if gammainccScalar(a, hi) <= q then break end
        hi *= 2
    end
    for _ = 1, 100 do
        local mid = (lo + hi) / 2
        if gammainccScalar(a, mid) > q then lo = mid else hi = mid end
        if hi - lo <= 1e-15 * math.max(1, hi) then break end
    end
    return (lo + hi) / 2
end

local function betacfScalar(a: number, b: number, x: number): number
    local qab = a + b
    local qap = a + 1
    local qam = a - 1
    local c = 1.0
    local d = 1 - qab * x / qap
    if math.abs(d) < FPMIN then d = FPMIN end
    d = 1 / d
    local h = d
    for m = 1, 1000 do
        local m2 = 2 * m
        local aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        if math.abs(d) < FPMIN then d = FPMIN end
        c = 1 + aa / c
        if math.abs(c) < FPMIN then c = FPMIN end
        d = 1 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        if math.abs(d) < FPMIN then d = FPMIN end
        c = 1 + aa / c
        if math.abs(c) < FPMIN then c = FPMIN end
        d = 1 / d
        local del = d * c
        h *= del
        if math.abs(del - 1) < 1e-16 then break end
    end
    return h
end

local function betaincScalar(a: number, b: number, x: number): number
    assert(a > 0, "special.betainc: input a must be > 0, got " .. tostring(a))
    assert(b > 0, "special.betainc: input b must be > 0, got " .. tostring(b))
    assert(x == x and x >= 0 and x <= 1, "special.betainc: input x must be in [0, 1], got " .. tostring(x))
    if x == 0 then return 0 end
    if x == 1 then return 1 end
    local bt = math.exp(lgamma_scalar(a + b) - lgamma_scalar(a) - lgamma_scalar(b) + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2) then
        return bt * betacfScalar(a, b, x) / a
    end
    return 1 - bt * betacfScalar(b, a, 1 - x) / b
end

local function multigammalnScalar(a: number, d: number): number
    assert(a > (d - 1) / 2, "special.multigammaln: input must be greater than (d - 1) / 2, got " .. tostring(a))
    local out = 0
    for j = 1, d do
        out += lgamma_scalar(a + (1 - j) / 2)
    end
    return out
end

local function numDeriv(fn: (number) -> number): (number) -> number
    return function(x: number): number
        local h = 1e-5 * math.max(1, math.abs(x))
        local ok1, f1 = pcall(fn, x + h)
        if not ok1 then return 0 end
        local ok2, f0 = pcall(fn, x - h)
        if ok2 then return (f1 - f0) / (2 * h) end
        local ok3, fc = pcall(fn, x)
        if ok3 then return (f1 - fc) / h end
        return 0
    end
end

local function wrapDerived(fn: (number) -> number): (Tensor) -> Tensor
    return wrap(fn, numDeriv(fn))
end

Special.bessel_j0 = wrapDerived(besselJ0)
Special.bessel_j1 = wrapDerived(besselJ1)
Special.bessel_y0 = wrapDerived(besselY0)
Special.bessel_y1 = wrapDerived(besselY1)
Special.modified_bessel_i0 = wrap(i0_scalar, i1_scalar)
Special.modified_bessel_i1 = wrap(i1_scalar, function(x: number): number
    if x == 0 then return 0.5 end
    return i0_scalar(x) - i1_scalar(x) / x
end)
Special.modified_bessel_k0 = wrapDerived(besselK0)
Special.modified_bessel_k1 = wrapDerived(besselK1)
Special.scaled_modified_bessel_k0 = wrapDerived(besselK0e)
Special.scaled_modified_bessel_k1 = wrapDerived(besselK1e)
Special.spherical_bessel_j0 = wrapDerived(sphericalJ0Scalar)
Special.airy_ai = wrapDerived(airyAiScalar)
Special.i0e = wrapDerived(i0eScalar)
Special.i1e = wrapDerived(i1eScalar)

Special.gammainc = function(a: Tensor, x: Tensor): Tensor
    C.check(a, "special.gammainc"); C.check(x, "special.gammainc")
    return C.binary(a, x, gammaincScalar)
end
Special.gammaincc = function(a: Tensor, x: Tensor): Tensor
    C.check(a, "special.gammaincc"); C.check(x, "special.gammaincc")
    return C.binary(a, x, gammainccScalar)
end
Special.gammaincinv = function(a: Tensor, p: Tensor): Tensor
    C.check(a, "special.gammaincinv"); C.check(p, "special.gammaincinv")
    return C.binary(a, p, gammaincinvScalar)
end
Special.gammainccinv = function(a: Tensor, q: Tensor): Tensor
    C.check(a, "special.gammainccinv"); C.check(q, "special.gammainccinv")
    return C.binary(a, q, gammainccinvScalar)
end

local function ternary(a: Tensor, b: Tensor, c: Tensor, name: string, fn: (number, number, number) -> number): Tensor
    local shape = C.broadcastShape(C.broadcastShape(a.shape, b.shape), c.shape)
    local ea, eb, ec = C.expandTo(a, shape), C.expandTo(b, shape), C.expandTo(c, shape)
    local av, bv, cv = C.flatTable(ea), C.flatTable(eb), C.flatTable(ec)
    local out = table.create(#av)
    for i = 1, #av do out[i] = fn(av[i], bv[i], cv[i]) end
    local dtype = C.Promote.Promote(C.Promote.Promote(a.dtype, b.dtype), c.dtype)
    return C.fromFlat(shape, out, dtype)
end

Special.betainc = function(a: Tensor, b: Tensor, x: Tensor): Tensor
    C.check(a, "special.betainc"); C.check(b, "special.betainc"); C.check(x, "special.betainc")
    C.refuseGrad("special.betainc", a, b, x)
    return ternary(a, b, x, "special.betainc", betaincScalar)
end

Special.multigammaln = function(a: Tensor, d: number): Tensor
    C.check(a, "special.multigammaln")
    assert(type(d) == "number" and d >= 1 and d % 1 == 0, "special.multigammaln: d must be a positive integer")
    local function fn(v: number): number return multigammalnScalar(v, d) end
    return C.unary(a, fn, numDeriv(fn))
end

return Special
