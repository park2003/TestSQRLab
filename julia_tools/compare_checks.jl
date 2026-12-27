# Compare the Julia check values (data/1226/julia_checks.csv) with the values printed by the Python notebook
# (1226_paper_blueprint_verification.ipynb outputs, "%.6g" format). Pairs checks by order and verifies the equation tag.
#   julia --project julia_tools/compare_checks.jl
# Flag rule: |jl − py| > max(1e-6·|py| (rel checks) or 1e-6 (abs checks), half a unit of the 6th printed digit).
# Checks marked "Strang residual" are exempt up to 2.3e-5 (known engine residual), as requested.
using JSON, Printf

const ROOT = dirname(@__DIR__)
nb = JSON.parsefile(joinpath(ROOT, "1226_paper_blueprint_verification.ipynb"))
pyrows = []
re = r"\[(ok|FAIL)\] Eq\. (\S+): (.*): (\S+) vs (\S+)  \((rel|abs) err (\S+), tol (\S+)\)"
for c in nb["cells"]
    c["cell_type"] == "code" || continue
    for o in get(c, "outputs", [])
        haskey(o, "text") || continue
        for line in split(join(o["text"]), '\n')
            m = match(re, line); m === nothing && continue
            push!(pyrows, (ok=m[1] == "ok", eq=m[2], what=m[3], got=parse(Float64, m[4]), gots=m[4], ref=parse(Float64, m[5]),
                           mode=m[6], err=parse(Float64, m[7])))
        end
    end
end

function readcsv(path)
    lines = readlines(path); hdr = split(lines[1], ',')
    rows = []
    for l in lines[2:end]
        f = String[]; buf = IOBuffer(); inq = false; i = 1
        while i <= lastindex(l)
            ch = l[i]
            if inq
                if ch == '"' && i < lastindex(l) && l[nextind(l, i)] == '"'; write(buf, '"'); i = nextind(l, i)
                elseif ch == '"'; inq = false
                else; write(buf, ch); end
            elseif ch == '"'; inq = true
            elseif ch == ','; push!(f, String(take!(buf)))
            else; write(buf, ch); end
            i = nextind(l, i)
        end
        push!(f, String(take!(buf)))
        push!(rows, Dict(zip(hdr, f)))
    end
    rows
end
jl = readcsv(joinpath(ROOT, "data", "1226", "julia_checks.csv"))

halfulp6(x) = x == 0 ? 0.0 : 0.5 * 10.0^(floor(log10(abs(x))) - 5)
out = []; nflag = 0; nexempt = 0
length(pyrows) == length(jl) || println("WARNING: $(length(pyrows)) Python checks vs $(length(jl)) Julia checks")
for i in 1:min(length(pyrows), length(jl))
    p = pyrows[i]; j = jl[i]
    g = parse(Float64, j["got"]); okj = j["ok"] == "true"
    eqmatch = p.eq == j["eq"]
    diff = abs(g - p.got)
    allow = max(p.mode == "rel" ? 1e-6 * abs(p.got) : 1e-6, halfulp6(p.got))
    rel = p.got == 0 ? diff : diff / abs(p.got)
    strang = occursin("Strang residual", p.what)
    flag = diff > allow
    status = !eqmatch ? "EQ-MISMATCH" : flag ? (strang && rel <= 2.3e-5 ? "exempt (Strang)" : "FLAG") : "match"
    status == "FLAG" && (global nflag += 1); status == "exempt (Strang)" && (global nexempt += 1)
    push!(out, (i=i, eq=p.eq, what=p.what, py=p.gots, jl=g, diff=diff, rel=rel, allow=allow, pyok=p.ok, jlok=okj, status=status))
end

open(joinpath(ROOT, "data", "1226", "python_vs_julia.csv"), "w") do io
    println(io, "index,eq,check,python_printed,julia,abs_diff,rel_diff,allowance,python_ok,julia_ok,status")
    q(s) = "\"" * replace(s, "\"" => "\"\"") * "\""
    for r in out
        println(io, join([r.i, q(r.eq), q(r.what), r.py, repr(r.jl), repr(r.diff), repr(r.rel), repr(r.allow), r.pyok, r.jlok, q(r.status)], ","))
    end
end
@printf("%d Python checks, %d Julia checks; %d match within the rule, %d exempt (Strang residual), %d flagged, %d tag mismatches\n",
        length(pyrows), length(jl), count(r -> r.status == "match", out), nexempt, nflag, count(r -> r.status == "EQ-MISMATCH", out))
@printf("pass/fail agreement: Python %d ok, Julia %d ok, verdict differs in %d checks\n",
        count(r -> r.pyok, out), count(r -> r.jlok, out), count(r -> r.pyok != r.jlok, out))
for r in out
    r.status == "match" && continue
    @printf("  #%-3d Eq. %-4s %-70s py %-12s jl %-14.8g |Δ| %.2e (rel %.2e)  %s\n", r.i, r.eq, first(r.what, 70), r.py, r.jl, r.diff, r.rel, r.status)
end
# largest relative differences among matches (for the summary)
println("largest relative differences among matching value checks (excluding residual checks with ref 0):")
for r in sort(filter(r -> r.status == "match" && abs(parse(Float64, r.py)) > 1e-3, out), by=r -> -r.rel)[1:min(8, end)]
    @printf("  #%-3d Eq. %-4s %-70s py %-12s jl %-14.8g rel %.2e\n", r.i, r.eq, first(r.what, 70), r.py, r.jl, r.rel)
end
