import click
import ssl
from atypicway.analysis import analyze_bpm, analyze_key, analyze_structure
from atypicway.separation import separate_stems
from atypicway.output import save_output

# Bypass SSL certificate verification for model download on macOS
ssl._create_default_https_context = ssl._create_unverified_context

@click.group()
def main():
    """AI Music Creation Studio (AtypicWay)"""
    pass

@main.command()
@click.argument('reference_track', type=click.Path(exists=True))
@click.option('--output', '-o', default='output', help='Output directory for stems and metadata.')
@click.option('--model', '-m', default='htdemucs_6s', help='Demucs model to use.')
@click.option('--segments', '-s', default=5, type=int, help='Number of segments for arrangement analysis.')
@click.option('--device', '-d', default=None, help='Device to use (cpu, mps, cuda).')
def extract(reference_track, output, model, segments, device):
    """Extract stems and perform musical analysis on a reference track."""
    click.echo(f"Processing: {reference_track}")
    
    # 1. Analyze
    click.echo("Analyzing BPM, Key, and Structure...")
    bpm = analyze_bpm(reference_track)
    key = analyze_key(reference_track)
    struct = analyze_structure(reference_track, n_segments=segments, bpm=bpm)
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

if __name__ == '__main__':
    main()
