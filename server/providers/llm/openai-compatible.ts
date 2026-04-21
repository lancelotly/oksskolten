import OpenAI from 'openai'
import { getSetting } from '../../db.js'
import type { LLMProvider, LLMMessageParams, LLMStreamResult } from './provider.js'

let cachedBaseUrl = ''
let cachedApiKey = ''
let cachedHeaders = ''
let cachedClient: OpenAI | null = null

export function getOpenaiCompatibleBaseUrl(): string {
  return getSetting('openai-compatible.base_url') || ''
}

export function getOpenaiCompatibleApiKey(): string {
  return getSetting('api_key.openai_compatible') || ''
}

export function getOpenaiCompatibleCustomHeaders(): Record<string, string> {
  const raw = getSetting('openai-compatible.custom_headers')
  if (!raw) return {}
  try {
    return JSON.parse(raw)
  } catch {
    return {}
  }
}

export function getOpenaiCompatibleClient(): OpenAI | null {
  const baseUrl = getOpenaiCompatibleBaseUrl()
  if (!baseUrl) return null
  const apiKey = getOpenaiCompatibleApiKey()
  const headers = getSetting('openai-compatible.custom_headers') || ''
  
  if (cachedClient && baseUrl === cachedBaseUrl && apiKey === cachedApiKey && headers === cachedHeaders) {
    return cachedClient
  }
  
  cachedBaseUrl = baseUrl
  cachedApiKey = apiKey
  cachedHeaders = headers
  
  const customHeaders = getOpenaiCompatibleCustomHeaders()
  
  cachedClient = new OpenAI({
    baseURL: baseUrl.replace(/\/+$/, ''),
    apiKey: apiKey || 'not-set',
    defaultHeaders: customHeaders,
  })
  return cachedClient
}

export const openaiCompatibleProvider: LLMProvider = {
  name: 'openai-compatible',

  requireKey() {
    if (!getOpenaiCompatibleBaseUrl()) {
      throw new Error('OPENAI_COMPATIBLE_BASE_URL_NOT_SET')
    }
  },

  async createMessage(params: LLMMessageParams): Promise<LLMStreamResult> {
    const client = getOpenaiCompatibleClient()
    if (!client) throw new Error('OpenAI Compatible client not configured')
    
    const messages: OpenAI.ChatCompletionMessageParam[] = []
    if (params.systemInstruction) {
      messages.push({ role: 'system', content: params.systemInstruction })
    }
    for (const m of params.messages) {
      messages.push({
        role: m.role === 'assistant' ? 'assistant' : 'user',
        content: m.content,
      })
    }

    const response = await client.chat.completions.create({
      model: params.model,
      max_completion_tokens: params.maxTokens,
      messages,
    })

    const text = response.choices[0]?.message?.content ?? ''
    return {
      text,
      inputTokens: response.usage?.prompt_tokens ?? 0,
      outputTokens: response.usage?.completion_tokens ?? 0,
    }
  },

  async streamMessage(params: LLMMessageParams, onText: (delta: string) => void): Promise<LLMStreamResult> {
    const client = getOpenaiCompatibleClient()
    if (!client) throw new Error('OpenAI Compatible client not configured')

    const messages: OpenAI.ChatCompletionMessageParam[] = []
    if (params.systemInstruction) {
      messages.push({ role: 'system', content: params.systemInstruction })
    }
    for (const m of params.messages) {
      messages.push({
        role: m.role === 'assistant' ? 'assistant' : 'user',
        content: m.content,
      })
    }

    const stream = await client.chat.completions.create({
      model: params.model,
      max_completion_tokens: params.maxTokens,
      messages,
      stream: true,
      stream_options: { include_usage: true },
    })

    let fullText = ''
    let inputTokens = 0
    let outputTokens = 0

    for await (const chunk of stream) {
      const delta = chunk.choices[0]?.delta?.content ?? ''
      if (delta) {
        fullText += delta
        onText(delta)
      }
      if (chunk.usage) {
        inputTokens = chunk.usage.prompt_tokens ?? inputTokens
        outputTokens = chunk.usage.completion_tokens ?? outputTokens
      }
    }

    return { text: fullText, inputTokens, outputTokens }
  },
}
