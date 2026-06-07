"""
FBX_AI CLI — Command-line interface for FBX model intelligence.

Usage:
    fbx_ai analyze <file.fbx>           Parse and analyze FBX file
    fbx_ai generate <prompt> -o out.fbx Generate FBX from text
    fbx_ai optimize <file.fbx>          Optimize FBX for performance
    fbx_ai qa <path>                    Quality assessment
    fbx_ai rig <file.obj> -o out.fbx    Auto-rig a mesh
"""

import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()


@click.group()
@click.version_option(version="0.1.0", prog_name="fbx_ai")
def cli():
    """FBX_AI — AI-Powered FBX 3D Model Intelligence"""
    pass


@cli.command()
@click.argument("file_path", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), help="Output JSON report file")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
def analyze(file_path: str, output: str = None, verbose: bool = False):
    """Parse and analyze an FBX file."""
    from fbx_ai.analyzer.parser import parse_fbx
    from fbx_ai.analyzer.metrics import compute_mesh_metrics
    
    console.print(f"[bold blue]Analyzing:[/] {file_path}")
    
    try:
        data = parse_fbx(file_path)
    except Exception as e:
        console.print(f"[bold red]Error:[/] {e}")
        sys.exit(1)
    
    # Print summary
    summary = data.summary()
    table = Table(title="FBX Summary")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")
    
    for key, value in summary.items():
        table.add_row(key.replace("_", " ").title(), str(value))
    
    console.print(table)
    
    # Compute metrics for each mesh
    for i, mesh in enumerate(data.meshes):
        console.print(f"\n[bold cyan]Mesh {i}: {mesh.name}[/]")
        metrics = compute_mesh_metrics(mesh)
        
        if verbose:
            console.print_json(json.dumps(metrics, indent=2, default=str))
        else:
            # Summary view
            tq = metrics.get("triangle_quality", {})
            m = metrics.get("manifold", {})
            console.print(f"  Vertices: {mesh.vertex_count:,}")
            console.print(f"  Faces: {mesh.face_count:,}")
            console.print(f"  Mean triangle quality: {tq.get('mean_quality', 'N/A'):.3f}")
            console.print(f"  Watertight: {m.get('is_watertight', 'N/A')}")
            console.print(f"  Manifold: {m.get('is_manifold', 'N/A')}")
            if tq.get("degenerate_count", 0) > 0:
                console.print(f"  [yellow]⚠ Degenerate triangles: {tq['degenerate_count']}[/]")
    
    # Save report
    if output:
        report = {
            "summary": summary,
            "meshes": [
                {
                    "name": mesh.name,
                    "metrics": compute_mesh_metrics(mesh),
                }
                for mesh in data.meshes
            ],
        }
        Path(output).write_text(json.dumps(report, indent=2, default=str))
        console.print(f"\n[green]Report saved to:[/] {output}")


@cli.command()
@click.argument("prompt")
@click.option("--output", "-o", required=True, type=click.Path(), help="Output FBX file")
@click.option("--api", type=click.Choice(["meshy", "tripo3d", "tripo"]), default="meshy")
def generate(prompt: str, output: str, api: str):
    """Generate FBX from a text prompt."""
    console.print(f"[bold green]Generating:[/] {prompt}")
    console.print(f"[bold cyan]API:[/] {api}")
    console.print(f"[bold cyan]Output:[/] {output}")
    console.print("\n[yellow]Generation module not yet implemented.[/]")
    console.print("Coming in Phase 4 — will integrate TripoSR, Meshy API, Tripo3D")


@cli.command()
@click.argument("file_path", type=click.Path(exists=True))
@click.option("--target-tris", "-t", type=int, default=10000, help="Target triangle count")
@click.option("--output", "-o", type=click.Path(), help="Output optimized FBX")
def optimize(file_path: str, target_tris: int, output: str = None):
    """Optimize FBX for performance (LOD, decimation, cleanup)."""
    console.print(f"[bold green]Optimizing:[/] {file_path}")
    console.print(f"[bold cyan]Target triangles:[/] {target_tris:,}")
    console.print("\n[yellow]Optimization module not yet implemented.[/]")
    console.print("Coming in Phase 3 — will support decimation, LOD, cleanup")


@cli.command()
@click.argument("path", type=click.Path(exists=True))
@click.option("--report", "-r", type=click.Path(), help="Output report file")
def qa(path: str, report: str = None):
    """Quality assessment for FBX assets."""
    console.print(f"[bold green]QA Scan:[/] {path}")
    console.print("\n[yellow]QA module not yet implemented.[/]")
    console.print("Coming in Phase 2 — will score geometry, UVs, materials")


@cli.command()
@click.argument("file_path", type=click.Path(exists=True))
@click.option("--output", "-o", required=True, type=click.Path(), help="Output rigged FBX")
def rig(file_path: str, output: str):
    """Auto-rig a mesh (add skeleton + skinning)."""
    console.print(f"[bold green]Rigging:[/] {file_path}")
    console.print(f"[bold cyan]Output:[/] {output}")
    console.print("\n[yellow]Rigging module not yet implemented.[/]")
    console.print("Coming in Phase 5 — will support biped auto-rigging")


def main():
    cli()


if __name__ == "__main__":
    main()
