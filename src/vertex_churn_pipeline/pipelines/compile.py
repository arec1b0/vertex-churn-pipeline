import logging
from kfp import compiler
from vertex_churn_pipeline.pipelines.training_pipeline import training_pipeline

logging.basicConfig(level=logging.INFO)

def compile_pipeline():
    pipeline_filename = "churn_pipeline.json"
    logging.info(f"Compiling pipeline to {pipeline_filename}...")
    
    compiler.Compiler().compile(
        pipeline_func=training_pipeline,
        package_path=pipeline_filename
    )
    
    logging.info("Compilation complete.")

if __name__ == "__main__":
    compile_pipeline()