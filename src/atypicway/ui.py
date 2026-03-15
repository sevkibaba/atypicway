import gradio as gr

def create_ui():
    """
    Creates and returns the Gradio UI for AtypicWay.
    This implementation will be expanded as tasks are completed.
    """
    with gr.Blocks(title="AtypicWay - AI Music Creation Studio") as demo:
        gr.Markdown("# AtypicWay - AI Music Creation Studio")
        
        with gr.Tabs() as tabs:
            with gr.Tab("Step 1: Reference & Stems", id=0):
                gr.Markdown("## Load Track & Separate Stems")
                # Placeholder for Phase 2
            
            with gr.Tab("Step 2: Generation", id=1):
                gr.Markdown("## Stem Generation & Iteration")
                # Placeholder for Phase 3
                
            with gr.Tab("Step 3: Extension", id=2):
                gr.Markdown("## Stem Extension")
                # Placeholder for Phase 4
                
    return demo
