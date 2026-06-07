"""
FBX_AI CLI — Command-line interface for camera pipeline.

Usage:
    fbx_ai extract <file.fbx>           Extract camera data from FBX
    fbx_ai normalize <file.fbx>         Normalize extracted data
    fbx_ai predict <file.fbx>           Predict camera path extension
    fbx_ai style <file.fbx>             Apply style transfer
    fbx_ai export <file.fbx> -o out     Export to JSON/CSV/FBX
    fbx_ai stream <file.fbx>            Start WebSocket streaming
    fbx_ai train <data_dir>             Train AI models
"""

import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

console = Console()


@click.group()
@click.version_option(version="0.1.0", prog_name="fbx_ai")
def cli():
    """FBX_AI — AI Camera Pipeline for Virtual Production"""
    pass


@cli.command()
@click.argument("file_path", type=click.Path(exists=True))
@click.option("--fps", type=float, default=30.0, help="Target framerate")
@click.option("--output", "-o", type=click.Path(), help="Output JSON file")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
def extract(file_path: str, fps: float, output: str = None, verbose: bool = False):
    """Extract camera tracking data from FBX file."""
    from fbx_ai.parser import parse_fbx_cameras
    
    console.print(f"[bold blue]Extracting cameras from:[/] {file_path}")
    
    try:
        clips = parse_fbx_cameras(file_path, fps)
    except Exception as e:
        console.print(f"[bold red]Error:[/] {e}")
        sys.exit(1)
    
    if not clips:
        console.print("[yellow]No camera animations found in FBX file.[/]")
        sys.exit(0)
    
    # Print summary
    table = Table(title="Camera Clips Found")
    table.add_column("Name", style="cyan")
    table.add_column("Frames", style="green")
    table.add_column("Duration", style="green")
    table.add_column("FPS", style="green")
    
    for clip in clips:
        table.add_row(
            clip.name,
            str(clip.frame_count),
            f"{clip.duration_sec:.2f}s",
            str(clip.fps),
        )
    
    console.print(table)
    
    # Save extracted data
    if output:
        data = {}
        for clip in clips:
            numpy_data = clip.to_numpy()
            data[clip.name] = {
                "fps": clip.fps,
                "frame_count": clip.frame_count,
                "duration_sec": clip.duration_sec,
                "times": numpy_data["times"].tolist(),
                "positions": numpy_data["positions"].tolist(),
                "quaternions": numpy_data["quaternions"].tolist(),
                "fovs": numpy_data["fovs"].tolist(),
            }
        
        Path(output).write_text(json.dumps(data, indent=2))
        console.print(f"\n[green]Data saved to:[/] {output}")


@cli.command()
@click.argument("file_path", type=click.Path(exists=True))
@click.option("--source-coords", type=click.Choice(["maya", "blender", "unreal"]), default="maya")
@click.option("--target-coords", type=click.Choice(["maya", "blender", "unreal"]), default="unreal")
@click.option("--target-fps", type=float, default=30.0, help="Target framerate")
@click.option("--output", "-o", type=click.Path(), help="Output normalized data")
def normalize(
    file_path: str,
    source_coords: str,
    target_coords: str,
    target_fps: float,
    output: str = None,
):
    """Normalize extracted camera data for AI consumption."""
    from fbx_ai.parser import parse_fbx_cameras
    from fbx_ai.normalize import (
        apply_coordinate_transform,
        resample_motion,
        compute_relative_motion,
        create_feature_vector,
        normalize_features,
    )
    
    console.print(f"[bold blue]Normalizing:[/] {file_path}")
    
    clips = parse_fbx_cameras(file_path, target_fps)
    if not clips:
        console.print("[yellow]No camera data found.[/]")
        sys.exit(0)
    
    clip = clips[0]  # Process first camera
    numpy_data = clip.to_numpy()
    
    # Step 1: Coordinate transform
    if source_coords != target_coords:
        console.print(f"[cyan]Coordinate transform:[/] {source_coords} → {target_coords}")
        positions, quaternions = apply_coordinate_transform(
            numpy_data["positions"],
            numpy_data["quaternions"],
            source=source_coords,
            target=target_coords,
        )
    else:
        positions = numpy_data["positions"]
        quaternions = numpy_data["quaternions"]
    
    # Step 2: Framerate resampling
    console.print(f"[cyan]Resampling to {target_fps} FPS[/]")
    resampled = resample_motion(
        numpy_data["times"],
        positions,
        quaternions,
        numpy_data["fovs"],
        original_fps=clip.fps,
        target_fps=target_fps,
    )
    
    # Step 3: Relative motion
    console.print("[cyan]Computing relative motion vectors[/]")
    relative = compute_relative_motion(
        resampled["times"],
        resampled["positions"],
        resampled["quaternions"],
        resampled["fovs"],
    )
    
    # Step 4: Feature vector
    features = create_feature_vector(
        relative["velocities"],
        relative["angular_velocities"],
        relative["quaternions"],
        relative["fov_deltas"],
    )
    
    # Step 5: Normalize features
    normalized, stats = normalize_features(features)
    
    console.print(f"[green]Normalized {len(normalized)} frames, {normalized.shape[1]} features[/]")
    
    if output:
        data = {
            "clip_name": clip.name,
            "fps": target_fps,
            "frame_count": len(normalized),
            "features": normalized.tolist(),
            "normalization_stats": {k: v.tolist() for k, v in stats.items()},
        }
        Path(output).write_text(json.dumps(data, indent=2))
        console.print(f"[green]Normalized data saved to:[/] {output}")


@cli.command()
@click.argument("file_path", type=click.Path(exists=True))
@click.option("--frames", "-n", type=int, default=200, help="Frames to predict")
@click.option("--model", type=click.Choice(["lstm", "tcn"]), default="lstm")
@click.option("--output", "-o", type=click.Path(), help="Output predicted path")
def predict(file_path: str, frames: int, model: str, output: str = None):
    """Predict/extend camera path using trained model."""
    console.print(f"[bold green]Predicting camera path:[/] {file_path}")
    console.print(f"[cyan]Model:[/] {model}, [cyan]Frames:[/] {frames}")
    console.print("\n[yellow]Prediction requires a trained model. Run 'fbx_ai train' first.[/]")


@cli.command()
@click.argument("file_path", type=click.Path(exists=True))
@click.option("--style", type=click.Choice(["handheld", "crane", "dolly", "smooth"]), default="handheld")
@click.option("--output", "-o", type=click.Path(), help="Output stylized path")
def style(file_path: str, style: str, output: str = None):
    """Apply style transfer to camera motion."""
    console.print(f"[bold green]Applying style:[/] {style}")
    console.print(f"[cyan]Input:[/] {file_path}")
    console.print("\n[yellow]Style transfer requires a trained model. Run 'fbx_ai train' first.[/]")


@cli.command()
@click.argument("file_path", type=click.Path(exists=True))
@click.option("--format", "-f", type=click.Choice(["fbx", "json", "csv"]), default="json")
@click.option("--output", "-o", type=click.Path(), required=True, help="Output file path")
def export(file_path: str, format: str, output: str):
    """Export camera data to production format."""
    from fbx_ai.parser import parse_fbx_cameras
    from fbx_ai.export import create_fbx_with_camera, export_to_json, export_to_csv, keyframes_from_numpy
    
    console.print(f"[bold blue]Exporting to {format.upper()}:[/] {output}")
    
    clips = parse_fbx_cameras(file_path)
    if not clips:
        console.print("[yellow]No camera data found.[/]")
        sys.exit(0)
    
    clip = clips[0]
    numpy_data = clip.to_numpy()
    keyframes = keyframes_from_numpy(
        numpy_data["times"],
        numpy_data["positions"],
        numpy_data["quaternions"],
        numpy_data["fovs"],
    )
    
    if format == "fbx":
        result = create_fbx_with_camera(output, keyframes)
    elif format == "json":
        result = export_to_json(keyframes, output)
    elif format == "csv":
        result = export_to_csv(keyframes, output)
    
    console.print(f"[green]Exported to:[/] {result}")


@cli.command()
@click.argument("file_path", type=click.Path(exists=True))
@click.option("--host", default="localhost", help="WebSocket host")
@click.option("--port", type=int, default=8765, help="WebSocket port")
@click.option("--fps", type=float, default=30.0, help="Playback framerate")
def stream(file_path: str, host: str, port: int, fps: float):
    """Start WebSocket streaming of camera data."""
    from fbx_ai.parser import parse_fbx_cameras
    from fbx_ai.export import start_streaming_server
    from fbx_ai.export.json_export import keyframes_from_numpy
    
    console.print(f"[bold green]Streaming camera data from:[/] {file_path}")
    console.print(f"[cyan]Server:[/] ws://{host}:{port}")
    console.print("[yellow]Press Ctrl+C to stop[/]")
    
    clips = parse_fbx_cameras(file_path, fps)
    if not clips:
        console.print("[yellow]No camera data found.[/]")
        sys.exit(0)
    
    clip = clips[0]
    numpy_data = clip.to_numpy()
    keyframes = keyframes_from_numpy(
        numpy_data["times"],
        numpy_data["positions"],
        numpy_data["quaternions"],
        numpy_data["fovs"],
    )
    
    try:
        start_streaming_server(keyframes, host, port, fps)
    except KeyboardInterrupt:
        console.print("\n[yellow]Streaming stopped.[/]")


@cli.command()
@click.argument("data_dir", type=click.Path(exists=True))
@click.option("--model", type=click.Choice(["predictor", "style", "framing"]), default="predictor")
@click.option("--epochs", type=int, default=100, help="Training epochs")
@click.option("--output", "-o", type=click.Path(), default="models/", help="Model output directory")
def train(data_dir: str, model: str, epochs: int, output: str):
    """Train AI models on camera movement dataset."""
    console.print(f"[bold green]Training {model} model[/]")
    console.print(f"[cyan]Data directory:[/] {data_dir}")
    console.print(f"[cyan]Epochs:[/] {epochs}")
    console.print(f"[cyan]Output:[/] {output}")
    console.print("\n[yellow]Training pipeline not yet implemented. Coming in Phase 3.[/]")


def main():
    cli()


if __name__ == "__main__":
    main()
