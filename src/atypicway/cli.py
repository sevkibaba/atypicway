import click
from atypicway.analysis import analyze_bpm, analyze_key, analyze_structure
from atypicway.separation import separate_stems
from atypicway.output import save_output

@click.group()
def main():
    """AI Music Creation Studio (AtypicWay)"""
    pass

@main.command()
@click.argument('reference_track', type=click.Path(exists=True))
@click.option('--output', '-o', default='output', help='Output directory for stems and metadata.')
@click.option('--model', '-m', default='htdemucs_6s', help='Demucs model to use.')
@click.option('--bars-per-segment', '-b', default=8, type=int, help='Align segment boundaries to this many bars.')
@click.option('--device', '-d', default=None, help='Device to use (cpu, mps, cuda).')
def extract(reference_track, output, model, bars_per_segment, device):
    """Extract stems and perform musical analysis on a reference track."""
    click.echo(f"Processing: {reference_track}")
    
    # 1. Analyze
    click.echo("Analyzing BPM, Key, and Structure...")
    bpm = analyze_bpm(reference_track)
    key = analyze_key(reference_track)
    struct = analyze_structure(reference_track, bars_per_segment=bars_per_segment, bpm=bpm)
    click.echo(f"  BPM: {bpm:.2f}")
    click.echo(f"  Key: {key}")
    click.echo(f"  Structure: {struct}")

    # 2. Separate
    click.echo(f"Separating stems using model: {model} on device: {device or 'auto'}...")
    stems = separate_stems(reference_track, model_name=model, device=device)

    # 3. Save
    click.echo(f"Saving stems and metadata to: {output}")
    metadata = {
        'source': reference_track,
        'bpm': bpm,
        'key': key,
        'boundaries': struct
    }
    # Assume 44100 as default or use the model samplerate (demucs htdemucs uses 44100)
    save_output(output, stems, metadata, 44100)
    
    click.echo("Extraction complete!")

@main.command()
@click.argument('track', type=click.Path(exists=True))
@click.option('--output', '-o', default='results', help='Output directory for the flow results.')
@click.option('--test', is_flag=True, help='Test mode: Cut first 15 seconds.')
@click.option('--background', '-b', is_flag=True, help='Run in background.')
def go_with_the_flow(track, output, test, background):
    """
    Run 'go-with-the-flow' pipeline: Separate stems and generate variations.
    """
    from atypicway.flows import go_with_the_flow as run_flow
    import multiprocessing
    import sys

    if background:
        click.echo(f"Starting 'go-with-the-flow' in background for: {track}")
        p = multiprocessing.Process(target=run_flow, args=(track, output, test), daemon=False)
        p.start()
        click.echo(f"  PID: {p.pid}")
        click.echo(f"  Check logs or output directory: {output}")
        # sys.exit(0) # Not needed here as click will finish
    else:
        click.echo(f"Starting 'go-with-the-flow' for: {track}")
        run_flow(track, output, test)
        click.echo("Flow complete!")

if __name__ == '__main__':
    main()
