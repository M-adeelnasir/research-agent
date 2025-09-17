'use client';

import { FormEvent, useState } from 'react';

interface Props {
  onSubmit: (query: string) => void;
  isStreaming: boolean;
}

export default function ResearchInput({ onSubmit, isStreaming }: Props) {
  const [query, setQuery] = useState('');

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const trimmed = query.trim();
    if (!trimmed || isStreaming) return;
    onSubmit(trimmed);
  };

  return (
    <form onSubmit={handleSubmit} className="flex gap-2 w-full">
      <input
        type="text"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        placeholder="Enter a research question..."
        disabled={isStreaming}
        className="flex-1 px-4 py-3 border border-gray-300 rounded-lg text-gray-900 placeholder-gray-400 focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:border-transparent disabled:bg-gray-100 disabled:cursor-not-allowed transition"
      />
      <button
        type="submit"
        disabled={isStreaming || !query.trim()}
        className="px-6 py-3 bg-indigo-600 text-white font-semibold rounded-lg hover:bg-indigo-700 disabled:bg-gray-400 disabled:cursor-not-allowed transition shadow-sm"
      >
        {isStreaming ? 'Researching…' : 'Research'}
      </button>
    </form>
  );
}
