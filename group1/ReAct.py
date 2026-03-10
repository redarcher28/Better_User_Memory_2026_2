import re
import json
import uuid
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Optional

try:
    from .LLMCompatibleClient import LLMCompatibleClient
    from .ToolExecutor import (
        ToolExecutor,
        get_rag_history,
        update_rag_vector_store,
        update_jcards_database,
    )
    from .RAG_query import Jcards_db, Embed_db
    from .new import build_system_prompt_with_warning
except ImportError:
    _group1_dir = Path(__file__).resolve().parent
    if str(_group1_dir) not in sys.path:
        sys.path.insert(0, str(_group1_dir))
    from LLMCompatibleClient import LLMCompatibleClient
    from ToolExecutor import (
        ToolExecutor,
        get_rag_history,
        update_rag_vector_store,
        update_jcards_database,
    )
    from RAG_query import Jcards_db, Embed_db
    from new import build_system_prompt_with_warning

# #region agent log
import os


LOG_PATH = r"d:\桌面\Better_User_Memory_2026_2\.cursor\debug.log"
def _log_debug(session_id, run_id, hypothesis_id, location, message, data):
    try:
        import json as _json
        import time
        log_dir = os.path.dirname(LOG_PATH)
        if not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(_json.dumps({"sessionId": session_id, "runId": run_id, "hypothesisId": hypothesis_id, "location": location, "message": message, "data": data, "timestamp": time.time() * 1000}, ensure_ascii=False) + "\n")
            f.flush()
    except Exception as e:
        print(f"[DEBUG LOG ERROR] {e}")

# 模块加载时立即写入日志
try:
    _log_debug("debug-session", "run1", "A", "ReAct.py:module_load", "模块开始加载", {})
except:
    pass
# #endregion

# 系统提示词模板
AGENT_SYSTEM_PROMPT = """
你是一个有能力调用外部工具的智能助手。每轮对话中，你会看到「当前 Jcards 列表」；系统已根据当前问题与 Jcards 注入相应级别的安全警示（见本系统提示前文）。需要检索历史对话片段时请使用 RAG 查询工具，需要增删改聊天记录或 Jcards 时请使用对应的修改工具。

可用工具如下:
{tools}


请严格按照以下格式进行回应:

Thought: 你的思考过程，用于分析问题、拆解任务和规划下一步行动。
Step: 你决定采取的步骤，必须是以下格式之一:
- `tool_name[tool_input]`: 调用一个可用工具。其中 GetRAGHistory 的 tool_input 为查询字符串；UpdateRAG 与 UpdateJcards 的 tool_input 为 JSON 字符串（见上方工具说明）。
- `Finish[最终答案]`: 当你认为已经获得最终答案时。
- 当你收集到足够的信息，能够回答用户的最终问题时，你必须在 Step: 字段后使用 `Finish["..."]` 来输出最终答案。

现在，请开始吧！
"""

# 用户输入以下命令之一时结束交互式会话
EXIT_COMMANDS = ("quit", "exit", "再见")


class ReActAgent:
    def __init__(
        self,
        llm_client: LLMCompatibleClient,
        tool_executor: ToolExecutor,
        jcards_db: Jcards_db,
        embed_db: Embed_db,
        max_steps: int = 5,
    ):
        self.llm_client = llm_client
        self.tool_executor = tool_executor
        self.jcards_db = jcards_db
        self.embed_db = embed_db
        self.max_steps = max_steps
        # route: 1-1 参数引用 self.history： # 将ReAct过程中的对话缓存起来，便于模型形成思维链
        self.history: List[str] = []

        # 注册三个包装后的工具，最后都会存在tool_executor.tools里
          # 例： self.tools = {
        #             "search": {
        #                 "name": "search",
        #                 "description": "在网络上搜索信息",
        #                 "func": self.search_web  # ← 存储函数引用
        #             },
        #             "calculate": {
        #                 "name": "calculate",
        #                 "description": "执行数学计算",
        #                 "func": self.calculate_expression  # ← 存储函数引用
        #             }
        # } 其中"func"键存储的是实际的callable类型

        # route: 0 注册所有要使用的工具
        # route: 0-1 向工具箱中注册一个新工具_wrap_get_rag_history
        tool_executor.registerTool(
            "GetRAGHistory",
            "从 RAG 中检索与查询相关的历史对话片段。输入为查询字符串（当前问题或关键词）。",
            self._wrap_get_rag_history,
        )
        # route: 0-2 向工具箱中注册一个新工具_wrap_update_rag
        tool_executor.registerTool(
            "UpdateRAG",
            """
            添加或修改 RAG 向量库中的聊天记录。输入为 JSON 字符串。
            **模型只需提供**（必须严格遵守）：
            - action：字符串，"Add" 或 "Correct"。
            - concluded_content：字符串。Add 为新增对话内容，Correct 为替换后的正确内容。
            - chunk_ids：Correct 时**必填**（要修改的 chunk 可追溯 ID 列表）；Add 时**必须省略**（不要传此字段）。
            - correct_behavior：仅 Correct 时有效，可选 "replace"（默认）或 "overwrite"。
            **由系统在工具内自动生成，模型请勿填写或虚构**：conversation_id、turn_id、speaker、timestamp（Add 时由工具包自动补全）。
            示例（Add）：{"action":"Add","concluded_content":"用户说：今天天气不错"}
            示例（Correct）：{"action":"Correct","concluded_content":"修正后的内容","chunk_ids":["chunk_abc"]}
            """,
            self._wrap_update_rag,
        )
        # route: 0-3 向工具箱中注册一个新工具_wrap_update_jcards
        tool_executor.registerTool(
            "UpdateJcards",
            """
            添加、修改或删除 Jcards 库中的卡片。输入为 JSON 字符串。
            **模型只需提供**（必须严格遵守）：
            - action：字符串，"Add"、"Correct" 或 "Delete"。
            - card_content：Add/Correct 时**必填**，Delete 时省略或 null。仅包含 title（必填）、body（必填）、tags（可选）。
            - card_ids：Correct/Delete 时**必填**（要修改或删除的卡片稳定 ID 列表）；Add 时省略或 []。
            **由系统在工具内自动生成，模型请勿填写或虚构**：card_content 内的 metadata（如 external_id 等由工具包自动补全）。
            示例（Add）：{"action":"Add","card_content":{"title":"待办","body":"完成报告"}}
            示例（Correct）：{"action":"Correct","card_content":{"title":"新标题","body":"新正文"},"card_ids":["card_001"]}
            示例（Delete）：{"action":"Delete","card_ids":["card_001","card_002"]}
            """,
            self._wrap_update_jcards,
        )
    # route: 1-5-1=>2 可以引用的工具之一：返回RAG片段拼接成的字符串， 将这个字符串给observation参数
    def _wrap_get_rag_history(self, tool_input: str) -> str:
        """包装 get_rag_history：tool_input 即 query，返回片段拼接成的字符串。"""
        try:
            # route: 2-1
            chunks = get_rag_history(
                query=tool_input.strip(),
                jcards_db=self.jcards_db,
                embed_db=self.embed_db,
            )
            if isinstance(chunks, list):
                # chunks 是列表，需要将列表中的字符串拼接起来
                return "\n".join(chunks) if chunks else "（未检索到相关历史片段。）"
            return str(chunks)
        except Exception as e:
            return f"RAG 查询出错: {e}"

    # route: 1-5-2=>3 可引用工具之一：更新 RAG 向量库，返回RAG更新情况作为 Observation 供模型下一轮推理
    def _wrap_update_rag(self, tool_input: str) -> str:
        """包装 update_rag_vector_store：解析 JSON 输入并写入/修正 RAG 向量库。

        tool_input 为模型 Step 中 UpdateRAG 的输入，须为合法 JSON。Add 时 conversation_id、
        turn_id、speaker、timestamp 由本函数自动补全；Correct 时 chunk_ids 必填。

        Args:
            tool_input: JSON 字符串，含 action（Add/Correct）、concluded_content、
                chunk_ids（Correct 时必填）、correct_behavior（可选）等。

        Returns:
            str: 执行结果描述（如 "upserted_ids: [...]" 或 "RAG 向量库已更新"），
            或错误信息。该字符串作为 Observation 追加到 history，供模型下一轮推理。
        """
        try:
            data = json.loads(tool_input.strip())
            action = data.get("action")
            concluded_content = data.get("concluded_content", "")
            # Add 时后端要求 chunk_ids 必须为 None；Correct 时使用传入的列表
            chunk_ids = data.get("chunk_ids")
            if action == "Add":
                chunk_ids = None
            elif action == "Correct" and chunk_ids is None:
                chunk_ids = []
            correct_behavior = data.get("correct_behavior", "replace")
            # 以下字段由系统在工具内生成，模型不必提供
            conversation_id = data.get("conversation_id") or ""
            turn_id = data.get("turn_id")
            speaker = data.get("speaker") or ""
            timestamp = data.get("timestamp") or ""
            if action == "Add":
                if not conversation_id:
                    conversation_id = str(uuid.uuid4())
                if turn_id is None or turn_id == "":
                    turn_id = 1
                else:
                    try:
                        turn_id = int(turn_id)
                    except (TypeError, ValueError):
                        turn_id = 1
                if not speaker:
                    speaker = "user"
                if not timestamp:
                    timestamp = datetime.now().isoformat()
            # route: 3-1
            result = update_rag_vector_store(
                action=action,
                concluded_content=concluded_content,
                chunk_ids=chunk_ids,
                conversation_id=conversation_id,
                turn_id=turn_id,
                speaker=speaker,
                timestamp=timestamp,
                correct_behavior=correct_behavior,
            )
            if result is None:
                return "RAG 向量库已更新（具体实现待后续补齐）。"
            upserted, updated, deleted, errors = result
            parts = []
            if upserted:
                parts.append(f"upserted_ids: {upserted}")
            if updated:
                parts.append(f"updated_ids: {updated}")
            if deleted:
                parts.append(f"deleted_ids: {deleted}")
            if errors:
                parts.append(f"errors: {errors}")
            return "; ".join(parts) if parts else "RAG 向量库已更新。"
        except json.JSONDecodeError as e:
            return f"UpdateRAG 输入不是合法 JSON: {e}"
        except Exception as e:
            return f"UpdateRAG 执行出错: {e}"

    # route: 1-5-3=>4 可引用工具之一：更新jcards库，返回jcards更新情况作为 Observation 供模型下一轮推理
    def _wrap_update_jcards(self, tool_input: str) -> str:
        """包装 update_jcards_database：tool_input 为 JSON，解析后调用；card_content.metadata 由系统在需要时自动补全。"""
        try:
            data = json.loads(tool_input.strip())
            action = data.get("action")
            card_content = data.get("card_content")
            card_ids = data.get("card_ids")
            # metadata 由系统生成，模型不必提供；若未提供则由工具包补全
            if card_content and isinstance(card_content, dict) and "metadata" not in card_content:
                card_content = {**card_content, "metadata": {"external_id": str(uuid.uuid4())}}
            result = update_jcards_database(
                action=action, card_content=card_content, card_ids=card_ids
            )
            if result is None:
                return "Jcards 已更新（具体实现待后续补齐）。"
            added_ids, updated_ids, deleted_ids, errors = result
            parts = []
            if added_ids:
                parts.append(f"added_ids: {added_ids}")
            if updated_ids:
                parts.append(f"updated_ids: {updated_ids}")
            if deleted_ids:
                parts.append(f"deleted_ids: {deleted_ids}")
            if errors:
                parts.append(f"errors: {errors}")
            return "; ".join(parts) if parts else "Jcards 已更新。"
        except json.JSONDecodeError as e:
            return f"UpdateJcards 输入不是合法 JSON: {e}"
        except Exception as e:
            return f"UpdateJcards 执行出错: {e}"




    # route: 1-1 执行单次推理循环：对当前问题运行 ReAct 步骤直至 Finish 或达到最大步数。
    def _process_single_turn(self, question: str) -> Optional[str]:
        """
        执行单次推理循环：对当前问题运行 ReAct 步骤直至 Finish 或达到最大步数。
        每轮对话开始时仅包含当前问题，历史信息需通过 RAG 工具检索获取。

        Args:
            question: 用户当前轮的问题。

        Returns:
            最终答案字符串，若未得到答案/出错/达最大步数则返回 None。
        """
        # #region agent log
        _log_debug("debug-session", "run1", "B", "ReAct.py:155", "_process_single_turn() 开始", {"question": question, "max_steps": self.max_steps})
        # #endregion

        self.history = [f"用户请求: {question}"]
        current_step = 0


        # REVIEW: 2. ReAct过程：Thought, Step, Observation
        while current_step < self.max_steps:
            current_step += 1
            print(f"\n--- 第 {current_step} 步 ---")
            # #region agent log
            _log_debug("debug-session", "run1", "B", "ReAct.py:167", "进入循环步骤", {"current_step": current_step, "max_steps": self.max_steps})
            # #endregion

            # 将jcards库中的所有jcards放入系统提示词
            try:
                jcards_list = self.jcards_db.get_Jcards_tostr()
            except Exception:
                jcards_list = []
            jcards_str = "\n".join(jcards_list) if jcards_list else "（暂无）"
            context_prefix = (
                f"当前 Jcards 列表：\n{jcards_str}\n\n---\n对话历史：\n"
            )

            # REVIEW: 3. base_system_prompt:
            # 把系统提示词模板中的 {tools} 替换成当前可用工具列表，
            # 生成最终的 base 系统提示词。
            base_system_prompt = AGENT_SYSTEM_PROMPT.format(
                # route: 1-1-1 
                tools=self.tool_executor.getAvailableTools()
            )
            # 将警示系统中的提示词加入系统提示词
            system_prompt = build_system_prompt_with_warning(
                question, jcards_list, base_system_prompt
            )
            # route: 1-1 参数引用
            # 将ReAct中的思考记录加入context_prefix， 现在其有jcards， 用户请求和思考记录
            prompt = context_prefix + "\n".join(self.history)

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]
            # #region agent log
            _log_debug("debug-session", "run1", "C", "ReAct.py:200", "调用 LLM 前", {"messages_count": len(messages)})
            # #endregion

            # 返回模型的单轮思考结果，可能包含引用的工具
            response_text = self.llm_client.think(messages=messages)
            # #region agent log
            _log_debug("debug-session", "run1", "C", "ReAct.py:201", "LLM 调用后", {"response_text": response_text[:200] if response_text else None, "is_empty": not response_text, "is_none": response_text is None})
            # #endregion
            if not response_text:
                print("错误：LLM未能返回有效响应。")
                # #region agent log
                _log_debug("debug-session", "run1", "C", "ReAct.py:203", "LLM 返回空，提前 break", {})
                # #endregion
                break

            # 
            self.history.append(response_text)
            # route: 1-2 
            thought, action = self._parse_output(response_text)
            # #region agent log
            _log_debug("debug-session", "run1", "D", "ReAct.py:206", "解析输出后", {"thought": thought[:100] if thought else None, "action": action, "has_thought": thought is not None, "has_action": action is not None})
            # #endregion
            if thought:
                print(f"🤔 思考: {thought}")
            else:
                print("警告：未能解析出有效的 Step。")
                # #region agent log
                _log_debug("debug-session", "run1", "D", "ReAct.py:210", "没有解析出 thought, 继续循环", {})
                # #endregion
                #FIXME: 不能因为未解析出思考内容就提前终止循环
                # break
                continue
            if action is None:
                self.history.append(
                    "Observation: 未能解析出 Step，请按格式输出 Step: tool_name[tool_input] 或 Finish[答案]。"
                )
                # #region agent log
                _log_debug("debug-session", "run1", "D", "ReAct.py:213", "action 为 None，继续循环", {})
                # #endregion
                continue
            # 如果模型决定退出ReAct循环，则输出最终思考结果
            if action.startswith("Finish"):
                # route: 1-3
                final_answer = self._parse_action_input(action)
                print(f"🎉 最终答案: {final_answer}")
                # #region agent log
                _log_debug("debug-session", "run1", "F", "ReAct.py:219", "检测到 Finish action，准备返回", {"final_answer": final_answer})
                # #endregion
                return final_answer
            # 引用工具
            tool_name, tool_input = self._parse_action(action)
            if not tool_name or tool_input is None:
                self.history.append("Observation: 无效的 Step 格式，请检查。")
                continue
            tool_input = tool_input.strip()
            if not tool_input:
                self.history.append(
                    "Observation: 工具输入不能为空，请提供有效的查询或 JSON。"
                )
                continue

            print(f"🎬 行动: {tool_name}[{tool_input}]")
            # route: 1-4 按 tool_name 获取注册的工具函数（GetRAGHistory/UpdateRAG/UpdateJcards 之一）
            tool_function = self.tool_executor.getTool(tool_name)
            # route: 1-5 执行工具。tool_function 为解耦调用，实际为 _wrap_get_rag_history / _wrap_update_rag / _wrap_update_jcards 之一；
            # 返回值类型均为 str，即工具执行结果（RAG 片段、更新确认或错误信息），作为 Observation 供模型下一轮推理。
            observation = (
                tool_function(tool_input)
                if tool_function
                else f"错误：未找到名为 '{tool_name}' 的工具。"
            )
            self.history.append(f"Observation: {observation}")
            print(f"👀 观察: {observation}")

        print("已达到最大步数，流程终止。")
        # #region agent log
        _log_debug("debug-session", "run1", "B", "ReAct.py:245", "达到最大步数，返回 None", {"current_step": current_step, "max_steps": self.max_steps})
        # #endregion
        return None


    def run(self, question: str) -> Optional[str]:
        """单次对话：对一个问题执行 ReAct 并返回最终答案。"""
        # #region agent log
        _log_debug("debug-session", "run1", "A", "ReAct.py:250", "run() 方法被调用", {"question": question})
        # #endregion
        result = self._process_single_turn(question)
        # #region agent log
        _log_debug("debug-session", "run1", "A", "ReAct.py:252", "run() 方法返回", {"result": result, "result_type": type(result).__name__, "is_none": result is None})
        # #endregion
        return result
    # route: 1 启动交互式对话
    def start_interactive_session(self) -> None:
        """启动交互式会话：支持用户多次输入，由用户输入退出命令结束对话。

        每轮对话独立处理，历史信息需通过 RAG 工具检索获取。
        """
        print("\n=== ReAct Agent 交互式会话 ===")
        print("输入 'quit'、'exit' 或 '再见' 结束对话。\n")

        while True:
            try:
                user_input = input("👤 您：").strip()
            except EOFError:
                print("\n🤖 Agent：再见！感谢与您的对话。")
                break

            if user_input.lower() in EXIT_COMMANDS:
                print("🤖 Agent：再见！感谢与您的对话。")
                break

            if not user_input:
                continue
            # route: 1-1 处理单轮对话
            result = self._process_single_turn(user_input)
            if result is not None:
                print(f"\n🤖 Agent：{result}\n")
            else:
                print("\n🤖 Agent：（本轮未能得到答案，您可以继续提问。）\n")


    # route: 1-2 函数引用：解析 LLM 输出的 Thought 与 Step 字段
    def _parse_output(self, text: str):
        """从 LLM 响应文本中解析 Thought 与 Step 字段。

        Args:
            text: LLM 返回的原始响应文本。

        Returns:
            tuple[Optional[str], Optional[str]]: (thought, action)。

            - thought (str | None): 模型思考过程的纯文本。由正则 `Thought: (.*)` 提取，
              例 "用户想了解天气，需要检索历史中的天气相关对话"。未匹配时为 None。

            - action (str | None): 模型决定的下一步动作。由正则 `Step: (.*?)` 提取，有两种格式：
              - 工具调用：`tool_name[tool_input]`，如 `GetRAGHistory[天气]`、`UpdateRAG[{"action":"Add",...}]`；
              - 结束回答：`Finish[最终答案]`。
              未匹配时为 None。
        """
        thought_match = re.search(r"Thought: (.*)", text)
        action_match = re.search(r"Step: (.*?)(?=\n\s*Thought:|\Z)", text, re.DOTALL)
        thought = thought_match.group(1).strip() if thought_match else None
        action = action_match.group(1).strip() if action_match else None
        return thought, action


    def _parse_action(self, action_text: str):
        match = re.match(r"(\w+)\[(.*)\]", action_text)
        return (match.group(1), match.group(2)) if match else (None, None)

    # route: 1-3 函数引用：从 Finish[答案] 格式中提取最终答案文本
    def _parse_action_input(self, action_text: str):
        """从 action 字符串中提取 Finish[答案] 的答案部分。

        优先用正则匹配，若失败则回退到字符串截取（处理格式细微差异）。

        Args:
            action_text: Step 解析得到的 action 字符串，如 "Finish[今天天气晴朗]"。

        Returns:
            str: 方括号内的答案文本，解析失败时返回空字符串。
        """
        match = re.match(r"Finish\[(.*)\]", action_text, re.DOTALL)
        if match:
            return match.group(1).strip()
        # 回退：若已判定为 Finish 但正则未匹配（如格式细微差异），截取 Finish[ 与末尾 ] 之间的内容
        if action_text.strip().startswith("Finish["):
            s = action_text.strip()
            if s.endswith("]"):
                return s[7:-1].strip()
        return ""


if __name__ == "__main__":
    print("ReAct.py 模块加载完成")
    import sys
    import traceback
    try:
        print("[DEBUG] 程序开始执行...")
        _log_debug("debug-session", "run1", "A", "ReAct.py:360", "程序开始执行", {"argv": sys.argv})
        print(f"[DEBUG] 日志已写入: {LOG_PATH}")
        # #endregion
        try:
            # LLMCompatibleClient 初始化
            llm = LLMCompatibleClient(
                model="deepseek-chat",
                apiKey="sk-55950ea43bc44fb58e5379fc9f2c1d2a",
                baseUrl="https://api.deepseek.com",
                timeout=60
            )
            # #region agent log
            _log_debug("debug-session", "run1", "A", "ReAct.py:363", "LLMCompatibleClient 初始化成功", {})
            # #endregion
        except Exception as e:
            # #region agent log
            _log_debug("debug-session", "run1", "A", "ReAct.py:366", "LLMCompatibleClient 初始化失败", {"error": str(e), "traceback": traceback.format_exc()})
            # #endregion
            print(f"[ERROR] LLMCompatibleClient 初始化失败: {e}")
            raise
        # ToolExecutor 初始化，实际工具实现类
        tool_executor = ToolExecutor()
        # Jcards_db 初始化，jcards的数据库类
        jcards_db = Jcards_db()
        # Embed_db 初始化，RAG的记忆向量数据库类
        embed_db = Embed_db()
        # #region agent log
        _log_debug("debug-session", "run1", "A", "ReAct.py:373", "所有组件初始化完成，创建 ReActAgent", {})
        # 创建agent，参数为openai模型类，工具类，jcards库类和RAG库类
        agent = ReActAgent(
            llm_client=llm,
            tool_executor=tool_executor,
            jcards_db=jcards_db,
            embed_db=embed_db,
        )
        # #region agent log
        _log_debug("debug-session", "run1", "A", "ReAct.py:381", "ReActAgent 创建成功", {})
        # #endregion

        # 单次对话逻辑： 默认进入交互式会话（用户问答环节）；传 --single-run 时只执行一次默认问题后退出
        if len(sys.argv) > 1 and sys.argv[1] == "--single-run":
            question = "根据历史对话和 Jcards，简要总结与我相关的重要信息；如需检索更多历史请使用 RAG 查询。"
            # #region agent log
            _log_debug("debug-session", "run1", "A", "ReAct.py:329", "主程序调用 run()", {"question": question})
            # #endregion
            print(f"[DEBUG] 准备调用 agent.run(question)...")
            result = agent.run(question)
            print(f"[DEBUG] agent.run() 返回: {result} (类型: {type(result)})")
            # #region agent log
            _log_debug("debug-session", "run1", "A", "ReAct.py:331", "主程序收到 run() 返回值", {"result": result, "result_type": type(result).__name__, "is_none": result is None, "will_print": False})
            # #endregion
            if result is not None:
                print(f"\n🤖 Agent 最终答案: {result}")
            else:
                print("\n⚠️ Agent 未能返回答案")
            print("[DEBUG] 程序执行完成")



        else:
            # route: 1 进入交互式对话
            agent.start_interactive_session()
            
    except Exception as e:
        error_msg = f"[FATAL ERROR] 程序执行出错: {e}\n{traceback.format_exc()}"
        print(error_msg)
        # #region agent log
        try:
            _log_debug("debug-session", "run1", "A", "ReAct.py:main_except", "程序执行出错", {"error": str(e), "traceback": traceback.format_exc()})
        except:
            pass
        # #endregion
        sys.exit(1)
