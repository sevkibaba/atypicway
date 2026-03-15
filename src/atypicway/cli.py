import click

@click.group()
def main():
    """AI Music Creation Studio (AtypicWay)"""
    pass

@main.command()
@click.argument('reference_track', type=click.Path(exists=True))
@click.option('--output', '-o', default='output', help='Output directory for stems and metadata.')
def extract(reference_track, output):
    """Extract stems and perform musical analysis on a reference track."""
    click.echo(f"Separating stems for: {reference_track}")
    click.echo(f"Output will be saved to: {output}")
    # Placeholder for extraction logic
    pass

if __name__ == '__main__':
    main()
