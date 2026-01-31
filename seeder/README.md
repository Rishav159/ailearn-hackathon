# Vector Store Utilities

CLI utility for managing the vector database via API. Supports adding documents, deleting documents, resetting the store, and getting information.

## Installation

The script requires the `requests` library:

```bash
pip install requests
```

Or install all project dependencies:

```bash
pip install -r requirements.txt
```

## Usage

The utility supports multiple commands. Use `python seeder/utils.py <command> --help` for detailed help on each command.

### Add Documents

Add documents to the vector store from a JSON file:

```bash
python seeder/utils.py add seeder/example_documents.json
```

**Options:**
- `--api-url`: Base URL of the API server (default: http://localhost:8000)
- `--skip-health-check`: Skip server health check

### Delete Documents

Delete specific documents by their IDs:

```bash
# Using command-line IDs
python seeder/utils.py delete --ids doc1 doc2 doc3

# Using a JSON file with IDs
python seeder/utils.py delete --file ids.json
```

**Options:**
- `--ids`: List of document IDs to delete (space-separated)
- `--file`: JSON file containing list of IDs (format: `["id1", "id2"]` or `{"ids": ["id1", "id2"]}`)
- `--force`: Skip confirmation prompt
- `--api-url`: Base URL of the API server
- `--skip-health-check`: Skip server health check

**Note:** The `--ids` and `--file` options are mutually exclusive. You must provide one.

### Reset Vector Store

Delete all documents from the vector store:

```bash
python seeder/utils.py reset
```

**Options:**
- `--force`: Skip confirmation prompt
- `--api-url`: Base URL of the API server
- `--skip-health-check`: Skip server health check

**Warning:** This operation cannot be undone!

### Get Information

Get information about the vector store:

```bash
python seeder/utils.py info
```

**Options:**
- `--api-url`: Base URL of the API server
- `--skip-health-check`: Skip server health check

## Document File Format

For the `add` command, the script expects a JSON file with the following structure:

```json
{
  "documents": [
    {
      "text": "The actual document content goes here...",
      "metadata": {
        "source": "document_source.txt",
        "title": "Document Title",
        "category": "category_name",
        "author": "Author Name"
      }
    }
  ]
}
```

### Fields

- **`documents`** (required): Array of document objects
- **`text`** (required): The document content as a string
- **`metadata`** (optional): Dictionary containing metadata about the document
  - Can contain any key-value pairs
  - Common fields: `source`, `title`, `category`, `author`, `date`, etc.
  - If not provided, an empty dictionary will be used

### Example

See `example_documents.json` for a complete example with multiple documents.

## Server Must Be Running

Make sure the API server is running before executing any commands:

```bash
python main.py
```

The utility will check server health by default before attempting operations.

## Examples

### Add documents from a file
```bash
python seeder/utils.py add seeder/example_documents.json
```

### Delete specific documents
```bash
python seeder/utils.py delete --ids chunk_0 chunk_1 chunk_2
```

### Delete documents from a file
```bash
# Create ids.json: ["chunk_0", "chunk_1"]
python seeder/utils.py delete --file ids.json
```

### Reset the entire store (with confirmation)
```bash
python seeder/utils.py reset
```

### Reset without confirmation
```bash
python seeder/utils.py reset --force
```

### Get store information
```bash
python seeder/utils.py info
```

### Use custom API URL
```bash
python seeder/utils.py add documents.json --api-url http://localhost:9000
```

## Error Handling

The utility provides:
- Clear error messages
- Server health checks
- Confirmation prompts for destructive operations
- Detailed error information from the API

## Tips

1. **Large Files**: For large document files, consider splitting them into smaller batches
2. **Metadata**: Always include meaningful metadata to help with document retrieval and organization
3. **Text Quality**: Ensure document text is clean and well-formatted for best embedding results
4. **Backup**: Consider backing up important data before using `reset`
5. **Document IDs**: When deleting, you need to know the document IDs. These are typically generated automatically when adding documents, but you can check the API response or use the `info` command to see document count

## Future Operations

The utility is designed to be extensible. Future operations can be easily added by:
1. Adding a new method to `VectorStoreClient` class
2. Creating a corresponding API endpoint
3. Adding a new subcommand in the `main()` function
4. Implementing the command handler function
