# Minimal notebook runner (no Jupyter needed).
#   julia --project -t auto julia_tools/nbrun.jl CELLS.jl OUT.ipynb [--no-exec]
# CELLS.jl is in "percent" format:
#   # %% [markdown]          the following comment lines (leading "# " stripped) form a markdown cell
#   # %% [markdown-from PY.ipynb K]   copy markdown cell K (0-based) verbatim from another notebook
#   # %%                     a code cell
# Code cells run in order in one module, with @__DIR__ = the notebook's folder. stdout/stderr go into stream outputs;
# PNG paths pushed to the module's `NB_FIGS` vector during a cell are embedded as image outputs.
using JSON, Base64, Printf

function parse_cells(path)
    cells = Any[]; cur = nothing; buf = String[]
    flush!() = cur === nothing || push!(cells, (cur, buf))
    for line in eachline(path)
        m = match(r"^# %%\s*(.*)$", line)
        if m !== nothing
            flush!(); buf = String[]
            tag = strip(m.captures[1])
            if tag == ""
                cur = (:code, nothing)
            elseif tag == "[markdown]"
                cur = (:markdown, nothing)
            elseif (mm = match(r"^\[markdown-from (\S+) (\d+)\]$", tag)) !== nothing
                cur = (:mdfrom, (mm.captures[1], parse(Int, mm.captures[2])))
            else
                error("unknown cell tag: $tag")
            end
            continue
        end
        push!(buf, line)
    end
    flush!()
    return cells
end

trimblank(lines) = (i = findfirst(!isempty ∘ strip, lines); j = findlast(!isempty ∘ strip, lines);
                    i === nothing ? String[] : lines[i:j])
srclines(s) = (ls = split(s, '\n'); [i < length(ls) ? ls[i] * "\n" : ls[i] for i in eachindex(ls)])

function run_cell(mod, code, fname)
    tmp = tempname(); err = nothing
    open(tmp, "w") do io
        redirect_stdout(io) do
            redirect_stderr(io) do
                try
                    Base.invokelatest(include_string, mod, code, fname)
                catch e
                    err = (e, catch_backtrace())
                end
            end
        end
    end
    out = read(tmp, String); rm(tmp)
    return out, err
end

function main(args)
    cellsfile, outfile = args[1], args[2]
    exec = !("--no-exec" in args)
    nbpath = abspath(outfile)
    cells = parse_cells(cellsfile)
    mod = Module(:NB)
    Core.eval(mod, :(const NB_FIGS = String[]))
    Core.eval(mod, :(include(p) = Base.include($mod, p)))
    nbcells = Any[]; count = 0; t_all = time()
    for (kind, lines) in cells
        if kind[1] == :markdown
            md = [startswith(l, "# ") ? l[3:end] : (l == "#" ? "" : l) for l in trimblank(lines)]
            push!(nbcells, Dict("cell_type" => "markdown", "metadata" => Dict(), "source" => srclines(join(md, "\n"))))
        elseif kind[1] == :mdfrom
            src, k = kind[2]
            py = JSON.parsefile(joinpath(dirname(nbpath), src))
            c = py["cells"][k+1]; c["cell_type"] == "markdown" || error("cell $k of $src is not markdown")
            push!(nbcells, Dict("cell_type" => "markdown", "metadata" => Dict(), "source" => c["source"]))
        else
            code = join(trimblank(lines), "\n"); count += 1
            outputs = Any[]
            if exec
                figs() = Base.invokelatest(getglobal, mod, :NB_FIGS)
                nfig = length(figs()); t0 = time()
                out, err = run_cell(mod, code, nbpath)
                dt = time() - t0
                isempty(out) || push!(outputs, Dict("output_type" => "stream", "name" => "stdout", "text" => srclines(out)))
                for p in figs()[nfig+1:end]
                    push!(outputs, Dict("output_type" => "display_data", "metadata" => Dict(),
                                        "data" => Dict("image/png" => base64encode(read(p)), "text/plain" => ["<Figure: $(basename(p))>"])))
                end
                @printf(stdout, "---- cell %d done in %.1f s\n", count, dt)
                print(stdout, out); flush(stdout)
                if err !== nothing
                    e, bt = err
                    msg = sprint(showerror, e)
                    tb = split(sprint(Base.show_backtrace, bt), '\n')
                    push!(outputs, Dict("output_type" => "error", "ename" => string(typeof(e)), "evalue" => msg, "traceback" => [msg; tb[1:min(end, 30)]]))
                    println(stdout, "ERROR in cell $count: ", msg); println(stdout, join(tb[1:min(end, 20)], "\n"))
                    push!(nbcells, Dict("cell_type" => "code", "metadata" => Dict(), "execution_count" => count,
                                        "source" => srclines(code), "outputs" => outputs))
                    write_nb(nbpath, nbcells); exit(1)
                end
            end
            push!(nbcells, Dict("cell_type" => "code", "metadata" => Dict(), "execution_count" => exec ? count : nothing,
                                "source" => srclines(code), "outputs" => outputs))
        end
    end
    write_nb(nbpath, nbcells)
    @printf(stdout, "wrote %s (%d cells) in %.0f s\n", outfile, length(nbcells), time() - t_all)
end

function write_nb(path, cells)
    nb = Dict("cells" => cells, "nbformat" => 4, "nbformat_minor" => 5,
              "metadata" => Dict("kernelspec" => Dict("display_name" => "Julia $(VERSION.major).$(VERSION.minor)", "language" => "julia",
                                                      "name" => "julia-$(VERSION.major).$(VERSION.minor)"),
                                 "language_info" => Dict("name" => "julia", "version" => string(VERSION), "file_extension" => ".jl",
                                                         "mimetype" => "application/julia")))
    open(path, "w") do io; JSON.print(io, nb, 1); end
end

main(ARGS)
