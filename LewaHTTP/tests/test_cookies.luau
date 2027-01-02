local Harness = require("./harness")
local Cookies = Harness.loadFile("Internal/Cookies")
local Suite = Harness.suite("cookies")
local suite = Suite

local now = 1700000000
suite:eq(Cookies.ParseHttpDate("Wed, 21 Oct 2015 07:28:00 GMT"), 1445412480, "IMF-fixdate parse")
suite:eq(Cookies.ParseHttpDate("bad date"), nil, "bad date nil")
suite:eq(Cookies.ParseHttpDate("Wed, 31 Feb 2015 07:28:00 GMT"), nil, "invalid day nil")
suite:eq(Cookies.ParseHttpDate("Thu, 29 Feb 2024 00:00:00 GMT"), 1709164800, "leap day parse")

local one = Cookies.ParseSetCookie("sid=abc; Path=/app; HttpOnly; Secure; SameSite=Lax", "api.example.com", "/x", now)
suite:eq(#one, 1, "one cookie parsed")
suite:eq(one[1].Cookie.Name, "sid", "cookie name")
suite:eq(one[1].Cookie.Value, "abc", "cookie value")
suite:eq(one[1].Cookie.Domain, "api.example.com", "default domain")
suite:eq(one[1].Cookie.HostOnly, true, "host-only default")
suite:eq(one[1].Cookie.Path, "/app", "path attribute")
suite:eq(one[1].Cookie.Secure, true, "secure flag")
suite:eq(one[1].Cookie.HttpOnly, true, "httponly flag")
suite:eq(one[1].Cookie.ExpiresAt, nil, "session expiry nil")
suite:eq(one[1].Delete, false, "not delete")

local domainCookie = Cookies.ParseSetCookie("a=1; Domain=.Example.com", "api.example.com", "/", now)
suite:eq(#domainCookie, 1, "domain cookie parsed")
suite:eq(domainCookie[1].Cookie.Domain, "example.com", "domain lowercased and dot removed")
suite:eq(domainCookie[1].Cookie.HostOnly, false, "domain attribute makes HostOnly false")
suite:eq(#Cookies.ParseSetCookie("a=1; Domain=other.com", "api.example.com", "/", now), 0, "foreign domain rejected")
suite:eq(#Cookies.ParseSetCookie("a=1; Domain=notexample.com", "example.com", "/", now), 0, "suffix boundary checked")

local defaultPath = Cookies.ParseSetCookie("a=1", "x.com", "/a/b/c", now)
suite:eq(defaultPath[1].Cookie.Path, "/a/b", "default path directory")
suite:eq(Cookies.ParseSetCookie("a=1", "x.com", "/", now)[1].Cookie.Path, "/", "default path root")
suite:eq(Cookies.ParseSetCookie("a=1", "x.com", "/only", now)[1].Cookie.Path, "/", "default path single segment")

local maxAge = Cookies.ParseSetCookie("a=1; Max-Age=60; Expires=Wed, 21 Oct 2015 07:28:00 GMT", "x.com", "/", now)
suite:eq(maxAge[1].Delete, false, "max-age wins over past expires")
suite:eq(maxAge[1].Cookie.ExpiresAt, now + 60, "max-age expiry")
local expired = Cookies.ParseSetCookie("a=1; Expires=Wed, 21 Oct 2015 07:28:00 GMT", "x.com", "/", now)
suite:eq(expired[1].Delete, true, "past expires deletes")
local zero = Cookies.ParseSetCookie("a=1; Max-Age=0", "x.com", "/", now)
suite:eq(zero[1].Delete, true, "max-age zero deletes")
local negative = Cookies.ParseSetCookie("a=1; Max-Age=-5", "x.com", "/", now)
suite:eq(negative[1].Delete, true, "negative max-age deletes")

local combined =
	Cookies.ParseSetCookie("a=1; Expires=Wed, 21 Oct 2015 07:28:00 GMT; Path=/, b=2; Path=/", "x.com", "/", now)
suite:eq(#combined, 2, "combined header splits around Expires comma")
suite:eq(combined[1].Cookie.Name, "a", "combined cookie 1")
suite:eq(combined[2].Cookie.Name, "b", "combined cookie 2")
suite:eq(#Cookies.ParseSetCookie("=empty; Path=/", "x.com", "/", now), 0, "empty name rejected")
suite:eq(#Cookies.ParseSetCookie("bad; Path=/", "x.com", "/", now), 0, "missing equals rejected")
suite:eq(#Cookies.ParseSetCookie("a=bad\nvalue", "x.com", "/", now), 0, "control value rejected")

local function cookie(name, value, domain, hostOnly, path, expiresAt)
	return {
		Name = name,
		Value = value,
		Domain = domain,
		HostOnly = hostOnly,
		Path = path,
		Secure = true,
		HttpOnly = false,
		ExpiresAt = expiresAt,
	}
end

local jar = {
	cookie("root", "1", "example.com", false, "/", nil),
	cookie("deep", "2", "example.com", false, "/a/b", nil),
	cookie("mid", "3", "example.com", false, "/a", nil),
	cookie("hostonly", "4", "api.example.com", true, "/", nil),
	cookie("otherhost", "5", "example.com", true, "/", nil),
	cookie("expired", "6", "example.com", false, "/", now - 1),
}
local header = Cookies.BuildHeader(jar, "api.example.com", "/a/b/c", now)
suite:eq(header, "deep=2; mid=3; root=1; hostonly=4", "cookie header order and matching")
suite:eq(Cookies.BuildHeader(jar, "api.example.com", "/ab", now), "root=1; hostonly=4", "path boundary matching")
suite:eq(Cookies.BuildHeader(jar, "other.com", "/", now), nil, "no matches returns nil")

assert(suite:report())
