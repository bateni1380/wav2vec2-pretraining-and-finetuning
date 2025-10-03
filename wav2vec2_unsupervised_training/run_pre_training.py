from src.pipeline.wav2vec_pretraining_pipeline import Wav2Vec2PretrainingPipeline

def main():
    pipeline = Wav2Vec2PretrainingPipeline('manifests/example_manifest.yaml')
    pipeline.train()

if __name__ == "__main__":
    main()
