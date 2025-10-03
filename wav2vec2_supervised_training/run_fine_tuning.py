from src.pipeline.wav2vec_fine_tuning_pipeline import Wav2Vec2FinetuningPipeline

def main():
    pipeline = Wav2Vec2FinetuningPipeline('manifests/example_manifest.yaml')
    pipeline.train()

if __name__ == "__main__":
    main()
