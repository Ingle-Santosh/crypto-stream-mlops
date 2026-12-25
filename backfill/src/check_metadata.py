from backfill.src.metadata import MetadataStore

if __name__ == "__main__":
    metadata = MetadataStore(read_only=True)
    print(metadata.show_all())
