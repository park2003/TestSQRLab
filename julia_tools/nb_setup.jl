# Shared setup for the 1226 Julia notebooks (Parts 2–4): environment, PaperLib, paper figure style, CSV writer.
# Same palette, sizes and rcParams as 1226_paper_blueprint_verification_julia.ipynb.
using Pkg; Pkg.activate(dirname(@__DIR__); io=devnull)
ENV["MPLBACKEND"] = "agg"
using LinearAlgebra, Printf
using PyPlot
include(joinpath(dirname(@__DIR__), "src", "PaperLib.jl")); using .PaperLib
BLAS.set_num_threads(1)
const ROOT = dirname(@__DIR__)
# NB_DAY (set before including this file) picks the output folders; default 1226.
const DAY = isdefined(@__MODULE__, :NB_DAY) ? NB_DAY : "1226"
const PAPER_NEW = joinpath(ROOT, "plots", DAY, "julia"); mkpath(PAPER_NEW)
const DATA_DIR = joinpath(ROOT, "data", DAY); mkpath(DATA_DIR)
const COLORS = ["#2E5EAA", "#D1495B", "#2A9D8F", "#E9A03B", "#6C4BA6", "#5C5C5C"]
rcP = PyPlot.PyDict(PyPlot.matplotlib."rcParams")
for (k, v) in ("font.size" => 8, "axes.labelsize" => 8.5, "xtick.labelsize" => 7.5, "ytick.labelsize" => 7.5,
               "legend.fontsize" => 6.8, "lines.linewidth" => 1.3, "lines.markersize" => 4.5, "axes.grid" => true,
               "grid.alpha" => 0.25, "axes.spines.top" => false, "axes.spines.right" => false, "legend.frameon" => false,
               "pdf.fonttype" => 42, "savefig.pad_inches" => 0.02, "mathtext.fontset" => "stix", "font.family" => "STIXGeneral", "axes.linewidth" => 0.7)
    rcP[k] = v
end
const W1 = (3.4, 2.45)
const W2 = (6.9, 2.5)
isdefined(@__MODULE__, :NB_FIGS) || (NB_FIGS = String[])
function panel_labels!(axs; x=-0.17, y=1.0)
    for (k, ax) in enumerate(axs)
        ax.text(x, y, "($('a' + k - 1))", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")
    end
end
function save_fig(fig, name; dir=PAPER_NEW)
    png = joinpath(dir, name * ".png")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    fig.savefig(joinpath(dir, name * ".pdf"), bbox_inches="tight", metadata=Dict("CreationDate" => nothing))
    push!(NB_FIGS, png)
    isdefined(Main, :IJulia) && display(fig)
    close(fig)
end
# Work queue: each thread takes the next item when it finishes one (`@threads :dynamic` hands every thread one contiguous
# block, which serialises the heavy items when the list is sorted by cost).
function tmap(fn, xs)
    GC.gc(true)                      # PyCall objects must never be finalised on a worker thread
    out = Vector{Any}(undef, length(xs)); next = Threads.Atomic{Int}(1)
    @sync for _ in 1:Threads.nthreads()
        Threads.@spawn while true
            i = Threads.atomic_add!(next, 1); i > length(xs) && break
            out[i] = fn(xs[i])
        end
    end
    return [o for o in out]
end
csvq(s::AbstractString) = "\"" * replace(s, "\"" => "\"\"") * "\""
csvq(x) = string(x)
"""write_csv(name, header, rows): rows are tuples/vectors; strings are quoted."""
function write_csv(name, header, rows)
    open(joinpath(DATA_DIR, name), "w") do io
        println(io, join(header, ","))
        for r in rows; println(io, join(csvq.(collect(r)), ",")); end
    end
    println("wrote data/$DAY/$name ($(length(rows)) rows)")
end
outer(v) = v * v'
