"""Hybrid retrieval system combining dense, sparse, and cross-encoder reranking."""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

from ..models.exceptions import RetrievalError
from ..models.metadata import RetrievalResult


class HybridRetriever:
    """Hybrid retrieval system with dense embeddings, BM25, and cross-encoder reranking."""
    
    def __init__(self, config: Dict[str, Any], storage_path: Path):
        """Initialize hybrid retriever.
        
        Args:
            config: Retrieval configuration
            storage_path: Path to storage directory
        """
        self.config = config
        self.storage_path = storage_path
        self.output_path = Path(config.get('output_path', './output'))
        
        # Initialize models
        self.embedding_model = SentenceTransformer(config['embedding_model'])
        self.reranker = CrossEncoder(config['reranker_model'])
        
        # Initialize indices
        self.vector_index = None
        self.bm25_index = None
        self.chunks_metadata = []
        
        # Configuration
        self.top_k_dense = config.get('top_k_dense', 10)
        self.top_k_sparse = config.get('top_k_sparse', 10)
        self.final_contexts = config.get('final_contexts', 6)
        self.bm25_weight = config.get('bm25_weight', 0.6)
        self.embedding_weight = config.get('embedding_weight', 0.4)
        
        # Load existing indices if available
        self._load_indices()
    
    def _load_indices(self) -> None:
        """Load existing indices from storage."""
        try:
            # Load chunks metadata
            metadata_path = self.storage_path / "chunks_metadata.json"
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    self.chunks_metadata = json.load(f)
            
            # Load FAISS index
            faiss_path = self.storage_path / "vector_index.faiss"
            if faiss_path.exists():
                self.vector_index = faiss.read_index(str(faiss_path))
            
            # Load BM25 index
            bm25_path = self.storage_path / "bm25_index.pkl"
            if bm25_path.exists():
                with open(bm25_path, 'rb') as f:
                    self.bm25_index = pickle.load(f)
                    
        except Exception as e:
            print(f"Warning: Could not load existing indices: {e}")
    
    def build_indices(self, chunks: List[Dict[str, Any]]) -> None:
        """Build retrieval indices from document chunks.
        
        Args:
            chunks: List of document chunks with metadata
        """
        try:
            # Store chunks metadata
            self.chunks_metadata = [chunk['metadata'].dict() for chunk in chunks]
            
            # Build dense index (FAISS)
            self._build_dense_index(chunks)
            
            # Build sparse index (BM25)
            self._build_sparse_index(chunks)
            
            # Save indices
            self._save_indices()
            
        except Exception as e:
            raise RetrievalError(f"Error building indices: {str(e)}")
    
    def _build_dense_index(self, chunks: List[Dict[str, Any]]) -> None:
        """Build FAISS vector index.
        
        Args:
            chunks: List of document chunks
        """
        # Extract chunk texts
        texts = [chunk['content'] for chunk in chunks]
        
        # Generate embeddings
        embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        
        # Create FAISS index
        dimension = embeddings.shape[1]
        self.vector_index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        self.vector_index.add(embeddings.astype('float32'))
    
    def _build_sparse_index(self, chunks: List[Dict[str, Any]]) -> None:
        """Build BM25 sparse index.
        
        Args:
            chunks: List of document chunks
        """
        # Tokenize chunk texts
        tokenized_texts = []
        for chunk in chunks:
            # Simple tokenization - in production, use more sophisticated NLP
            tokens = chunk['content'].lower().split()
            tokenized_texts.append(tokens)
        
        # Create BM25 index
        self.bm25_index = BM25Okapi(tokenized_texts)
    
    def _save_indices(self) -> None:
        """Save indices to storage."""
        try:
            # Save chunks metadata
            metadata_path = self.storage_path / "chunks_metadata.json"
            with open(metadata_path, 'w') as f:
                json.dump(self.chunks_metadata, f, indent=2, default=str)
            
            # Save FAISS index
            if self.vector_index:
                faiss_path = self.storage_path / "vector_index.faiss"
                faiss.write_index(self.vector_index, str(faiss_path))
            
            # Save BM25 index
            if self.bm25_index:
                bm25_path = self.storage_path / "bm25_index.pkl"
                with open(bm25_path, 'wb') as f:
                    pickle.dump(self.bm25_index, f)
                    
        except Exception as e:
            raise RetrievalError(f"Error saving indices: {str(e)}")
    
    def retrieve(self, query: str, filters: Optional[Dict[str, Any]] = None) -> List[RetrievalResult]:
        """Retrieve relevant chunks using hybrid retrieval.
        
        Args:
            query: Search query
            filters: Optional metadata filters
            
        Returns:
            List of retrieval results
        """
        try:
            # Stage 1: Dense retrieval
            dense_results = self._dense_retrieve(query)
            
            # Stage 2: Sparse retrieval
            sparse_results = self._sparse_retrieve(query)
            
            # Stage 3: Merge and deduplicate
            merged_results = self._merge_results(dense_results, sparse_results)
            
            # Stage 4: Apply metadata filters
            filtered_results = self._apply_filters(merged_results, filters)
            
            # Stage 5: Cross-encoder reranking
            reranked_results = self._rerank(query, filtered_results)
            
            # Stage 6: Select final contexts
            final_results = reranked_results[:self.final_contexts]
            
            # Write stage dumps for debugging
            self._write_stage_dumps(query, dense_results, sparse_results, 
                                  merged_results, filtered_results, reranked_results)
            
            return final_results
            
        except Exception as e:
            raise RetrievalError(f"Error during retrieval: {str(e)}")
    
    def _dense_retrieve(self, query: str) -> List[Dict[str, Any]]:
        """Perform dense retrieval using FAISS.
        
        Args:
            query: Search query
            
        Returns:
            List of dense retrieval results
        """
        if not self.vector_index:
            return []
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query])
        faiss.normalize_L2(query_embedding)
        
        # Search index
        scores, indices = self.vector_index.search(
            query_embedding.astype('float32'), 
            self.top_k_dense
        )
        
        # Create results
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < len(self.chunks_metadata):
                metadata = self.chunks_metadata[idx]
                results.append({
                    'chunk_id': metadata.get('chunk_id', f"chunk_{idx}"),
                    'content': self._get_chunk_content(idx),
                    'metadata': metadata,
                    'score': float(score),
                    'retrieval_method': 'dense',
                    'rank': i + 1
                })
        
        return results
    
    def _sparse_retrieve(self, query: str) -> List[Dict[str, Any]]:
        """Perform sparse retrieval using BM25.
        
        Args:
            query: Search query
            
        Returns:
            List of sparse retrieval results
        """
        if not self.bm25_index:
            return []
        
        # Tokenize query
        query_tokens = query.lower().split()
        
        # Get BM25 scores
        scores = self.bm25_index.get_scores(query_tokens)
        
        # Get top results
        top_indices = np.argsort(scores)[::-1][:self.top_k_sparse]
        
        # Create results
        results = []
        for i, idx in enumerate(top_indices):
            if idx < len(self.chunks_metadata):
                metadata = self.chunks_metadata[idx]
                # Normalize BM25 score to [0, 1] range
                normalized_score = float(scores[idx]) / max(scores) if max(scores) > 0 else 0.0
                
                results.append({
                    'chunk_id': metadata.get('chunk_id', f"chunk_{idx}"),
                    'content': self._get_chunk_content(idx),
                    'metadata': metadata,
                    'score': normalized_score,
                    'retrieval_method': 'sparse',
                    'rank': i + 1
                })
        
        return results
    
    def _merge_results(self, dense_results: List[Dict[str, Any]], 
                      sparse_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Merge dense and sparse results with hybrid scoring.
        
        Args:
            dense_results: Dense retrieval results
            sparse_results: Sparse retrieval results
            
        Returns:
            Merged results with hybrid scores
        """
        # Create lookup for quick access
        result_lookup = {}
        
        # Process dense results
        for result in dense_results:
            chunk_id = result['chunk_id']
            result_lookup[chunk_id] = {
                'dense_score': result['score'],
                'sparse_score': 0.0,
                'result': result
            }
        
        # Process sparse results
        for result in sparse_results:
            chunk_id = result['chunk_id']
            if chunk_id in result_lookup:
                result_lookup[chunk_id]['sparse_score'] = result['score']
            else:
                result_lookup[chunk_id] = {
                    'dense_score': 0.0,
                    'sparse_score': result['score'],
                    'result': result
                }
        
        # Calculate hybrid scores
        merged_results = []
        for chunk_id, scores in result_lookup.items():
            hybrid_score = (
                scores['dense_score'] * self.embedding_weight +
                scores['sparse_score'] * self.bm25_weight
            )
            
            result = scores['result'].copy()
            result['score'] = hybrid_score
            result['retrieval_method'] = 'hybrid'
            
            merged_results.append(result)
        
        # Sort by hybrid score
        merged_results.sort(key=lambda x: x['score'], reverse=True)
        
        # Reassign ranks
        for i, result in enumerate(merged_results):
            result['rank'] = i + 1
        
        return merged_results
    
    def _apply_filters(self, results: List[Dict[str, Any]], 
                      filters: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Apply metadata filters to results.
        
        Args:
            results: Retrieval results
            filters: Metadata filters
            
        Returns:
            Filtered results
        """
        if not filters:
            return results
        
        filtered_results = []
        
        for result in results:
            metadata = result['metadata']
            
            # Check if result passes all filters
            passes_filters = True
            
            for filter_key, filter_value in filters.items():
                if filter_key == 'patient_id':
                    if metadata.get('patient_id') != filter_value:
                        passes_filters = False
                        break
                
                elif filter_key == 'section_type':
                    if metadata.get('section_type') != filter_value:
                        passes_filters = False
                        break
                
                elif filter_key == 'date_range':
                    start_date, end_date = filter_value
                    result_date = metadata.get('report_date') or metadata.get('intake_date')
                    if result_date:
                        try:
                            from datetime import datetime
                            if isinstance(result_date, str):
                                result_date = datetime.fromisoformat(result_date.replace('Z', '+00:00'))
                            
                            if start_date and result_date < start_date:
                                passes_filters = False
                                break
                            if end_date and result_date > end_date:
                                passes_filters = False
                                break
                        except:
                            passes_filters = False
                            break
                
                elif filter_key == 'panel_name':
                    if metadata.get('panel_name') != filter_value:
                        passes_filters = False
                        break
            
            if passes_filters:
                filtered_results.append(result)
        
        return filtered_results
    
    def _rerank(self, query: str, results: List[Dict[str, Any]]) -> List[RetrievalResult]:
        """Rerank results using cross-encoder.
        
        Args:
            query: Search query
            results: Results to rerank
            
        Returns:
            Reranked results
        """
        if not results:
            return []
        
        # Prepare query-document pairs for cross-encoder
        query_doc_pairs = []
        for result in results:
            # Truncate content if too long for cross-encoder
            content = result['content'][:1000]  # Limit content length
            query_doc_pairs.append([query, content])
        
        # Get cross-encoder scores
        try:
            cross_scores = self.reranker.predict(query_doc_pairs)
        except Exception as e:
            print(f"Warning: Cross-encoder failed, using original scores: {e}")
            cross_scores = [result['score'] for result in results]
        
        # Update scores and create RetrievalResult objects
        reranked_results = []
        for i, (result, cross_score) in enumerate(zip(results, cross_scores)):
            # Combine original score with cross-encoder score
            final_score = (result['score'] + cross_score) / 2
            
            retrieval_result = RetrievalResult(
                chunk_id=result['chunk_id'],
                content=result['content'],
                metadata=result['metadata'],
                score=final_score,
                retrieval_method=result['retrieval_method'],
                rank=i + 1
            )
            reranked_results.append(retrieval_result)
        
        # Sort by final score
        reranked_results.sort(key=lambda x: x.score, reverse=True)
        
        # Reassign ranks
        for i, result in enumerate(reranked_results):
            result.rank = i + 1
        
        return reranked_results
    
    def _get_chunk_content(self, chunk_idx: int) -> str:
        """Get chunk content by index.
        
        Args:
            chunk_idx: Chunk index
            
        Returns:
            Chunk content
        """
        # This is a simplified version - in production, you'd store content separately
        # or have a more sophisticated content retrieval system
        return f"Content for chunk {chunk_idx}"
    
    def _write_stage_dumps(self, query: str, dense_results: List[Dict[str, Any]],
                          sparse_results: List[Dict[str, Any]], merged_results: List[Dict[str, Any]],
                          filtered_results: List[Dict[str, Any]], reranked_results: List[RetrievalResult]) -> None:
        """Write stage dumps for debugging and analysis.
        
        Args:
            query: Search query
            dense_results: Dense retrieval results
            sparse_results: Sparse retrieval results
            merged_results: Merged results
            filtered_results: Filtered results
            reranked_results: Final reranked results
        """
        try:
            self.output_path.mkdir(exist_ok=True)
            
            # Write retrieved chunks
            with open(self.output_path / "retrieved_chunks.txt", "w") as f:
                f.write(f"Query: {query}\n\n")
                f.write("=== DENSE RETRIEVAL ===\n")
                for result in dense_results:
                    f.write(f"Rank {result['rank']}: {result['chunk_id']} (Score: {result['score']:.4f})\n")
                
                f.write("\n=== SPARSE RETRIEVAL ===\n")
                for result in sparse_results:
                    f.write(f"Rank {result['rank']}: {result['chunk_id']} (Score: {result['score']:.4f})\n")
            
            # Write filtered chunks
            with open(self.output_path / "filtered_chunks.txt", "w") as f:
                f.write(f"Query: {query}\n\n")
                f.write("=== MERGED RESULTS ===\n")
                for result in merged_results:
                    f.write(f"Rank {result['rank']}: {result['chunk_id']} (Score: {result['score']:.4f})\n")
                
                f.write("\n=== FILTERED RESULTS ===\n")
                for result in filtered_results:
                    f.write(f"Rank {result['rank']}: {result['chunk_id']} (Score: {result['score']:.4f})\n")
            
            # Write reranked chunks
            with open(self.output_path / "reranked_chunks.txt", "w") as f:
                f.write(f"Query: {query}\n\n")
                f.write("=== FINAL RERANKED RESULTS ===\n")
                for result in reranked_results:
                    f.write(f"Rank {result.rank}: {result.chunk_id} (Score: {result.score:.4f})\n")
                    f.write(f"  Method: {result.retrieval_method}\n")
                    f.write(f"  Content: {result.content[:200]}...\n\n")
                    
        except Exception as e:
            print(f"Warning: Could not write stage dumps: {e}")
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the retrieval indices.
        
        Returns:
            Dictionary with index statistics
        """
        stats = {
            'total_chunks': len(self.chunks_metadata),
            'dense_index': 'loaded' if self.vector_index else 'not_loaded',
            'sparse_index': 'loaded' if self.bm25_index else 'not_loaded',
            'reranker': 'loaded' if self.reranker else 'not_loaded'
        }
        
        if self.vector_index:
            stats['vector_dimension'] = self.vector_index.d
            stats['vector_total'] = self.vector_index.ntotal
        
        return stats

