"""
合同智能审查与谈判 Agent — 完整可运行代码
架构：
  Parser Agent → { Compliance Agent, Risk Agent, Commercial Agent } → Chief Reviewer Agent
  → 谈判模拟模块 (甲方视角 vs 乙方视角, 多轮反制话术生成)

依赖: langgraph>=1.0 langchain-openai pydantic python-dotenv langgraph-supervisor
"""

import json
import os
from typing import Optional, List, Dict, Any

from dotenv import load_dotenv
load_dotenv()

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver
from typing import TypedDict, Annotated
import operator

# ═══════════════════════════════════════════════════════════
# 0. 数据模型
# ═══════════════════════════════════════════════════════════

class Party(BaseModel):
    """合同当事方"""
    name: str = Field(description="名称")
    role: str = Field(description="角色, 如甲方/乙方/买方/卖方")

class Clause(BaseModel):
    """单个条款"""
    clause_type: str = Field(description="条款类型, 如 Termination / Indemnification / Liability / IP / Payment / Governing Law / Confidentiality")
    title: str = Field(description="条款标题")
    full_text: str = Field(description="条款完整原文")
    key_terms: List[str] = Field(default_factory=list, description="关键术语/数字")
    risk_level: Optional[str] = Field(None, description="风险等级: Critical / High / Medium / Low / Acceptable")
    risk_rationale: Optional[str] = Field(None, description="风险评估依据")
    suggested_revision: Optional[str] = Field(None, description="修改建议")
    compliance_issue: Optional[str] = Field(None, description="合规问题")
    commercial_concern: Optional[str] = Field(None, description="商务条件问题")

class ParsedContract(BaseModel):
    """合同解析结果"""
    contract_title: str = Field(description="合同标题")
    contract_type: str = Field(description="合同类型: NDA / Employment / Vendor / Service / License / Other")
    parties: List[Party] = Field(default_factory=list)
    governing_law: Optional[str] = None
    effective_date: Optional[str] = None
    clauses: List[Clause] = Field(default_factory=list)

class RiskMatrix(BaseModel):
    """风险矩阵"""
    critical_count: int = 0
    high_count: int = 0
    medium_count: int = 0
    low_count: int = 0
    summary: str = ""

class ReviewReport(BaseModel):
    """最终审查报告"""
    contract_info: ParsedContract
    risk_matrix: RiskMatrix
    compliance_findings: List[str] = Field(default_factory=list)
    risk_findings: List[str] = Field(default_factory=list)
    commercial_findings: List[str] = Field(default_factory=list)
    overall_recommendation: str = ""
    negotiation_stance: Optional[str] = None
    counterarguments: List[Dict[str, str]] = Field(default_factory=list)

# ═══════════════════════════════════════════════════════════
# 1. LLM 初始化
# ═══════════════════════════════════════════════════════════

llm = ChatOpenAI(model="gpt-4o", temperature=0)

# ═══════════════════════════════════════════════════════════
# 2. 模拟合同样本 (实际场景改为文件上传+OCR)
# ═══════════════════════════════════════════════════════════

SAMPLE_CONTRACT = """
软件产品采购与实施服务合同

甲方（采购方）：星辰科技有限公司
乙方（服务方）：云帆数据技术有限公司

第一条 付款条款
1.1 甲方应于本合同签订后 3 个工作日内支付合同总金额 120 万元的 50% 即 60 万元作为预付款。
1.2 乙方完成系统部署并通过甲方初步验收后，甲方支付合同总金额的 30% 即 36 万元。
1.3 项目终验合格后，甲方支付剩余 20% 即 24 万元。但甲方有权在终验后保留 10% 质保金，质保期 12 个月。

第二条 知识产权
2.1 乙方在本合同项下开发的全部软件代码、文档及成果的知识产权归乙方所有。
2.2 甲方仅获得在本合同约定范围内的非独占、不可转让的使用许可。
2.3 若甲方需要对软件进行二次开发，须经乙方书面同意并另行支付费用。

第三条 责任限制
3.1 在任何情况下，乙方因本合同产生的累计赔偿总额不超过甲方已支付的合同款项。
3.2 乙方对甲方的间接损失、利润损失、数据丢失不承担任何责任。

第四条 终止条款
4.1 任何一方可提前 30 天书面通知对方终止本合同。
4.2 若甲方提前终止，已支付的款项不予退还，且甲方应支付乙方截至终止日已完成工作的费用。
4.3 若乙方提前终止，应退还已收取的全部款项。

第五条 保密条款
5.1 双方应对合同内容及履行过程中获取的对方商业秘密严格保密。
5.2 保密义务在合同终止后持续 2 年。

第六条 争议解决
6.1 因本合同产生的争议，双方应友好协商解决；协商不成的，提交乙方所在地人民法院管辖。
"""

# ═══════════════════════════════════════════════════════════
# 3. 状态类型定义 (LangGraph 核心)
# ═══════════════════════════════════════════════════════════

class ContractState(TypedDict):
    raw_text: str                                          # 原始合同文本
    parsed_contract: Optional[ParsedContract]              # 解析后的结构化合同
    risk_matrix: Optional[RiskMatrix]                      # 风险矩阵
    compliance_findings: Annotated[List[str], operator.add] # 合规审查发现
    risk_findings: Annotated[List[str], operator.add]       # 风险审查发现
    commercial_findings: Annotated[List[str], operator.add] # 商务审查发现
    review_report: Optional[ReviewReport]                   # 最终报告
    error: Optional[str]                                    # 错误信息

# ═══════════════════════════════════════════════════════════
# 4. Agent 节点实现
# ═══════════════════════════════════════════════════════════

# ─────────────────────────
# 4.1 Parser Agent: 合同结构化解析
# ─────────────────────────

PARSER_PROMPT = """你是一位资深的合同解析专家。请严格分析以下合同文本，提取所有结构化信息。

要求：
1. 识别合同类型、标题、当事方
2. 将所有条款逐一提取，分类为：Payment, IP, Liability, Termination, Confidentiality, Governing Law, Indemnification, Warranty, Other
3. 提取每个条款中的关键数字、日期、金额
4. 输出严格符合 JSON 格式的结果

合同文本：
{contract_text}

请以 JSON 格式返回，结构如下：
{{
  "contract_title": "string",
  "contract_type": "NDA|Employment|Vendor|Service|License|Other",
  "parties": [{{"name": "string", "role": "string"}}],
  "governing_law": "string or null",
  "effective_date": "string or null",
  "clauses": [
    {{
      "clause_type": "Payment|IP|Liability|Termination|Confidentiality|GoverningLaw|Indemnification|Warranty|Other",
      "title": "string",
      "full_text": "string",
      "key_terms": ["string"]
    }}
  ]
}}
"""

def parser_agent(state: ContractState) -> ContractState:
    """Parser Agent: 将原始合同文本解析为结构化数据"""
    print("[Parser Agent] 开始解析合同结构...")

    try:
        response = llm.invoke(PARSER_PROMPT.format(contract_text=state["raw_text"]))
        content = response.content.strip()

        # 清理 markdown 代码块标记
        if content.startswith("```"):
            content = content.split("\n", 1)[1]
            if content.endswith("```"):
                content = content[:content.rfind("```")].strip()

        parsed_dict = json.loads(content)
        state["parsed_contract"] = ParsedContract(**parsed_dict)

        print(f"[Parser Agent] 解析完成: 识别到 {len(state['parsed_contract'].clauses)} 个条款, "
              f"合同类型: {state['parsed_contract'].contract_type}")

    except Exception as e:
        state["error"] = f"Parser Agent 失败: {str(e)}"
        print(f"[Parser Agent] 错误: {e}")

    return state

# ─────────────────────────
# 4.2 Compliance Agent: 合规审查
# ─────────────────────────

COMPLIANCE_PROMPT = """你是一位企业法务合规专家。请对以下合同条款进行合规审查，重点关注：

1. 条款是否符合中国《民法典》合同编的基本规定
2. 是否存在显失公平的格式条款
3. 管辖条款是否合理 (参见《民事诉讼法》第34条)
4. 知识产权归属条款是否存在法律风险
5. 保密条款的保护期是否合理

对每个条款，指出具体的合规问题。只输出发现的问题，不要输出无问题的条款。

合同信息：
{contract_json}

请以 JSON 格式返回：
{{
  "findings": [
    {{
      "clause_title": "条款名",
      "issue": "具体合规问题描述",
      "legal_basis": "法律依据",
      "severity": "Critical|High|Medium|Low"
    }}
  ]
}}"""

def compliance_agent(state: ContractState) -> ContractState:
    """Compliance Agent: 进行法律合规性审查"""
    print("[Compliance Agent] 开始合规审查...")

    if state.get("error"):
        return state

    try:
        contract_json = state["parsed_contract"].model_dump_json(indent=2)
        response = llm.invoke(COMPLIANCE_PROMPT.format(contract_json=contract_json))
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1]
            if content.endswith("```"):
                content = content[:content.rfind("```")].strip()

        findings_data = json.loads(content)
        for f in findings_data.get("findings", []):
            finding_str = f"[{f['severity']}] {f['clause_title']}: {f['issue']} (依据: {f['legal_basis']})"
            state["compliance_findings"].append(finding_str)

        print(f"[Compliance Agent] 发现 {len(findings_data.get('findings', []))} 个合规问题")

    except Exception as e:
        state["error"] = f"Compliance Agent 失败: {str(e)}"
        print(f"[Compliance Agent] 错误: {e}")

    return state

# ─────────────────────────
# 4.3 Risk Agent: 商业风险评估
# ─────────────────────────

RISK_PROMPT = """你是一位合同风险分析专家。请对以下合同的每一条款进行风险评估，重点关注：

1. 责任限制条款 (Liability)：是否存在赔偿上限过低的问题
2. 终止条款 (Termination)：是否存在对某一方不合理的终止条件
3. 赔偿/知识产权 (IP)：知识产权归属是否对买方不利
4. 付款条款 (Payment)：付款节奏是否对付款方存在风险
5. 保密条款 (Confidentiality)：保密期是否过短、范围是否过窄

对每个条款给出风险等级和修改建议。

合同信息：
{contract_json}

请以 JSON 格式返回：
{{
  "risk_assessments": [
    {{
      "clause_title": "string",
      "risk_level": "Critical|High|Medium|Low|Acceptable",
      "rationale": "风险评估依据",
      "suggested_revision": "修改建议"
    }}
  ]
}}"""

def risk_agent(state: ContractState) -> ContractState:
    """Risk Agent: 商业风险评估"""
    print("[Risk Agent] 开始风险评估...")

    if state.get("error"):
        return state

    try:
        contract_json = state["parsed_contract"].model_dump_json(indent=2)
        response = llm.invoke(RISK_PROMPT.format(contract_json=contract_json))
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1]
            if content.endswith("```"):
                content = content[:content.rfind("```")].strip()

        risk_data = json.loads(content)

        # 统计风险等级
        counts = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0, "Acceptable": 0}
        for item in risk_data.get("risk_assessments", []):
            level = item["risk_level"]
            counts[level] = counts.get(level, 0) + 1
            finding_str = f"[{level}] {item['clause_title']}: {item['rationale']}"
            state["risk_findings"].append(finding_str)

            # 将风险信息回填到 parsed_contract 中
            for clause in state["parsed_contract"].clauses:
                if clause.title == item["clause_title"]:
                    clause.risk_level = level
                    clause.risk_rationale = item["rationale"]
                    clause.suggested_revision = item.get("suggested_revision")

        state["risk_matrix"] = RiskMatrix(
            critical_count=counts["Critical"],
            high_count=counts["High"],
            medium_count=counts["Medium"],
            low_count=counts["Low"],
            summary=f"总计发现 {sum(counts.values())} 个风险项: "
                    f"危急 {counts['Critical']}, 高 {counts['High']}, "
                    f"中 {counts['Medium']}, 低 {counts['Low']}"
        )

        print(f"[Risk Agent] 评估完成: {state['risk_matrix'].summary}")

    except Exception as e:
        state["error"] = f"Risk Agent 失败: {str(e)}"
        print(f"[Risk Agent] 错误: {e}")

    return state

# ─────────────────────────
# 4.4 Commercial Agent: 商务条件分析
# ─────────────────────────

COMMERCIAL_PROMPT = """你是一位商业谈判顾问。请对以下合同的商务条件进行分析，重点关注：

1. 付款条件是否合理 (预付款比例、里程碑设置、质保金比例)
2. 价格与市场行情的对比
3. 违约责任是否对等
4. 合同期限和续约条件
5. 是否存在隐性成本

以甲方(付款方/采购方)的立场进行分析。

合同信息：
{contract_json}

已有风险评估：
{risk_findings}

请以 JSON 格式返回：
{{
  "findings": [
    {{
      "issue_type": "付款条件|违约责任|期限|隐性成本|其他",
      "concern": "具体商务问题",
      "suggestion": "谈判建议",
      "priority": "Critical|High|Medium|Low"
    }}
  ]
}}"""

def commercial_agent(state: ContractState) -> ContractState:
    """Commercial Agent: 商务条件分析"""
    print("[Commercial Agent] 开始商务条件分析...")

    if state.get("error"):
        return state

    try:
        contract_json = state["parsed_contract"].model_dump_json(indent=2)
        risk_findings = "\n".join(state["risk_findings"]) if state["risk_findings"] else "无"
        response = llm.invoke(
            COMMERCIAL_PROMPT.format(contract_json=contract_json, risk_findings=risk_findings)
        )
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1]
            if content.endswith("```"):
                content = content[:content.rfind("```")].strip()

        commercial_data = json.loads(content)
        for f in commercial_data.get("findings", []):
            finding_str = f"[{f['priority']}] {f['issue_type']}: {f['concern']} → 建议: {f['suggestion']}"
            state["commercial_findings"].append(finding_str)

        print(f"[Commercial Agent] 发现 {len(commercial_data.get('findings', []))} 个商务问题")

    except Exception as e:
        state["error"] = f"Commercial Agent 失败: {str(e)}"
        print(f"[Commercial Agent] 错误: {e}")

    return state

# ─────────────────────────
# 4.5 Chief Reviewer Agent: 综合分析与推荐
# ─────────────────────────

CHIEF_REVIEWER_PROMPT = """你是一位首席法务官。请综合以下审查结果，生成最终审查报告与行动建议。

合同概要：
- 标题: {title}
- 类型: {contract_type}
- 当事方: {parties}

合规审查发现：
{compliance_findings}

风险评估发现：
{risk_findings}

商务条件分析：
{commercial_findings}

风险矩阵：
{risk_summary}

请以 JSON 格式输出：
{{
  "overall_recommendation": "综合建议 (签署/有条件签署/不建议签署)",
  "key_negotiation_points": ["最需要谈判的3个条款"],
  "red_lines": ["不可妥协的底线条款"],
  "accepted_clauses": ["可以接受的条款"]
}}"""

def chief_reviewer_agent(state: ContractState) -> ContractState:
    """Chief Reviewer Agent: 综合分析与最终建议"""
    print("[Chief Reviewer] 开始综合分析...")

    if state.get("error"):
        return state

    try:
        pc = state["parsed_contract"]
        parties_str = ", ".join(f"{p.name}({p.role})" for p in pc.parties)
        compliance_str = "\n".join(state["compliance_findings"]) if state["compliance_findings"] else "无"
        risk_str = "\n".join(state["risk_findings"]) if state["risk_findings"] else "无"
        commercial_str = "\n".join(state["commercial_findings"]) if state["commercial_findings"] else "无"

        response = llm.invoke(
            CHIEF_REVIEWER_PROMPT.format(
                title=pc.contract_title,
                contract_type=pc.contract_type,
                parties=parties_str,
                compliance_findings=compliance_str,
                risk_findings=risk_str,
                commercial_findings=commercial_str,
                risk_summary=state["risk_matrix"].summary if state["risk_matrix"] else "无"
            )
        )
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1]
            if content.endswith("```"):
                content = content[:content.rfind("```")].strip()

        chief_data = json.loads(content)

        state["review_report"] = ReviewReport(
            contract_info=state["parsed_contract"],
            risk_matrix=state["risk_matrix"] or RiskMatrix(),
            compliance_findings=state["compliance_findings"],
            risk_findings=state["risk_findings"],
            commercial_findings=state["commercial_findings"],
            overall_recommendation=chief_data.get("overall_recommendation", ""),
            counterarguments=[]  # 在下一步谈判模块填充
        )

        print(f"[Chief Reviewer] 综合分析完成: {chief_data.get('overall_recommendation', '')}")

    except Exception as e:
        state["error"] = f"Chief Reviewer 失败: {str(e)}"
        print(f"[Chief Reviewer] 错误: {e}")

    return state

# ─────────────────────────
# 4.6 谈判模拟 Agent (多轮博弈)
# ─────────────────────────

NEGOTIATION_PROMPT = """你正在模拟一场合同谈判。你的委托人是{my_side}，对方是{opponent_side}。

# 合同背景
{contract_summary}

# 你的委托人关注的核心条款 (按优先级排序)
{key_concerns}

# 当前谈判轮次: 第{round_num}轮
{history}

# 任务
1. 模拟对方({opponent_side})可能提出的反对理由
2. 为你的委托人({my_side})生成有说服力的反制话术和替代方案
3. 如果这是最后一轮，给出"建议接受"或"建议坚持"的最终判断

输出 JSON 格式:
{{
  "opponent_expected_stance": "对方可能的态度",
  "opponent_counterargument": "对方可能的反对理由",
  "our_rebuttal": "我们的反制话术",
  "fallback_position": "我们的妥协底线/替代方案",
  "round_assessment": "本轮判断"
}}
"""

def negotiation_simulator(state: ContractState, num_rounds: int = 2) -> ContractState:
    """
    谈判模拟: 以甲方视角模拟与乙方的多轮谈判，生成反制话术
    这是核心的"谈判博弈"长链推理模块
    """
    print(f"\n=== [谈判模拟器] 启动 {num_rounds} 轮谈判模拟 ===\n")

    if state.get("error") or not state.get("review_report"):
        return state

    pc = state["parsed_contract"]
    report = state["review_report"]

    # 识别甲方 (采购方) 和乙方 (服务方)
    our_side = next((p.name for p in pc.parties if "采购" in p.role or "甲" in p.role), "甲方")
    opponent_side = next((p.name for p in pc.parties if "服务" in p.role or "乙" in p.role), "乙方")

    # 收集需要谈判的关键条款 (高风险项)
    negotiation_points = []
    for f in state["risk_findings"] + state["commercial_findings"]:
        if "Critical" in f or "High" in f:
            negotiation_points.append(f)

    if not negotiation_points:
        negotiation_points = state["risk_findings"][:3] if state["risk_findings"] else ["无显著争议点"]

    contract_summary = f"""
    合同: {pc.contract_title}
    类型: {pc.contract_type}
    甲方: {our_side}
    乙方: {opponent_side}
    核心争议条款: {', '.join(negotiation_points[:5])}
    """

    history = "谈判开始。"

    for rnd in range(1, num_rounds + 1):
        print(f"  [谈判模拟] 第 {rnd}/{num_rounds} 轮...")

        prompt = NEGOTIATION_PROMPT.format(
            my_side=our_side,
            opponent_side=opponent_side,
            contract_summary=contract_summary,
            key_concerns="\n".join(negotiation_points[:5]),
            round_num=rnd,
            history=history
        )

        response = llm.invoke(prompt)
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1]
            if content.endswith("```"):
                content = content[:content.rfind("```")].strip()

        round_result = json.loads(content)

        report.counterarguments.append({
            "round": str(rnd),
            "opponent_stance": round_result.get("opponent_expected_stance", ""),
            "opponent_counter": round_result.get("opponent_counterargument", ""),
            "our_rebuttal": round_result.get("our_rebuttal", ""),
            "fallback": round_result.get("fallback_position", ""),
            "assessment": round_result.get("round_assessment", "")
        })

        # 更新谈判历史 (带记忆的长链推理)
        history += f"""
        第{rnd}轮:
        - 对方态度: {round_result.get('opponent_expected_stance', '')}
        - 我们回应: {round_result.get('our_rebuttal', '')}
        - 结果: {round_result.get('round_assessment', '')}
        """

    # 最终谈判立场
    report.negotiation_stance = (
        f"经过 {num_rounds} 轮模拟谈判，建议对以下条款重点争取：\n"
        + "\n".join(f"  • {p}" for p in negotiation_points[:3])
        + "\n\n底线条款不可妥协，其他条款可在合理范围内让步。"
    )

    print(f"\n=== [谈判模拟器] 完成，生成 {len(report.counterarguments)} 轮博弈记录 ===\n")

    return state

# ═══════════════════════════════════════════════════════════
# 5. 构建 LangGraph 工作流
# ═══════════════════════════════════════════════════════════

def build_graph() -> StateGraph:
    """构建多 Agent 协作图"""
    workflow = StateGraph(ContractState)

    # 添加节点
    workflow.add_node("parser", parser_agent)
    workflow.add_node("compliance", compliance_agent)
    workflow.add_node("risk", risk_agent)
    workflow.add_node("commercial", commercial_agent)
    workflow.add_node("chief_reviewer", chief_reviewer_agent)

    # 定义边: Parser 之后并行执行三个专业审查
    workflow.set_entry_point("parser")
    workflow.add_edge("parser", "compliance")
    workflow.add_edge("parser", "risk")
    workflow.add_edge("parser", "commercial")

    # 三个审查完成后汇聚到 Chief Reviewer
    workflow.add_edge("compliance", "chief_reviewer")
    workflow.add_edge("risk", "chief_reviewer")
    workflow.add_edge("commercial", "chief_reviewer")

    # Chief Reviewer 完成后结束
    workflow.add_edge("chief_reviewer", END)

    return workflow

# ═══════════════════════════════════════════════════════════
# 6. 主运行入口
# ═══════════════════════════════════════════════════════════

def run_contract_review(contract_text: str, enable_negotiation: bool = True,
                        negotiation_rounds: int = 2) -> ReviewReport:
    """
    运行合同审查 + 可选谈判模拟
    
    Args:
        contract_text: 合同全文
        enable_negotiation: 是否启用谈判模拟
        negotiation_rounds: 谈判轮数
    
    Returns:
        ReviewReport: 完整的审查报告
    """
    print("=" * 70)
    print("      合同智能审查与谈判 Agent 系统")
    print("=" * 70)

    # --- 阶段一: 多 Agent 审查 ---
    workflow = build_graph()
    graph = workflow.compile(checkpointer=InMemorySaver())

    initial_state: ContractState = {
        "raw_text": contract_text,
        "parsed_contract": None,
        "risk_matrix": None,
        "compliance_findings": [],
        "risk_findings": [],
        "commercial_findings": [],
        "review_report": None,
        "error": None
    }

    config = {"configurable": {"thread_id": "contract-review-001"}, "recursion_limit": 30}

    print("\n>>> 阶段一: 多 Agent 审查\n")
    result = graph.invoke(initial_state, config)

    if result.get("error"):
        print(f"\n!!! 系统错误: {result['error']} !!!")
        return ReviewReport(
            contract_info=ParsedContract(contract_title="ERROR", contract_type="Other"),
            risk_matrix=RiskMatrix(),
            overall_recommendation=f"审查失败: {result['error']}"
        )

    # --- 阶段二: 谈判模拟 (长链推理) ---
    if enable_negotiation and result.get("review_report"):
        print("\n>>> 阶段二: 谈判博弈模拟 (多轮长链推理)\n")
        result = negotiation_simulator(result, num_rounds=negotiation_rounds)

    return result["review_report"]


def print_report(report: ReviewReport):
    """格式化打印审查报告"""
    print("\n" + "=" * 70)
    print("                  最终审查报告")
    print("=" * 70)

    print(f"\n📄 合同: {report.contract_info.contract_title}")
    print(f"📂 类型: {report.contract_info.contract_type}")
    parties = ", ".join(f"{p.name}({p.role})" for p in report.contract_info.parties)
    print(f"👥 当事方: {parties}")

    print(f"\n{'─' * 50}")
    print("📊 风险矩阵")
    print(f"{'─' * 50}")
    print(f"  🔴 Critical: {report.risk_matrix.critical_count}")
    print(f"  🟠 High:     {report.risk_matrix.high_count}")
    print(f"  🟡 Medium:   {report.risk_matrix.medium_count}")
    print(f"  🟢 Low:      {report.risk_matrix.low_count}")
    print(f"  📝 {report.risk_matrix.summary}")

    if report.compliance_findings:
        print(f"\n{'─' * 50}")
        print("⚖️ 合规审查发现")
        print(f"{'─' * 50}")
        for f in report.compliance_findings:
            print(f"  • {f}")

    if report.risk_findings:
        print(f"\n{'─' * 50}")
        print("🚨 风险评估发现")
        print(f"{'─' * 50}")
        for f in report.risk_findings:
            print(f"  • {f}")

    if report.commercial_findings:
        print(f"\n{'─' * 50}")
        print("💼 商务条件分析")
        print(f"{'─' * 50}")
        for f in report.commercial_findings:
            print(f"  • {f}")

    print(f"\n{'─' * 50}")
    print("✅ 综合建议")
    print(f"{'─' * 50}")
    print(f"  {report.overall_recommendation}")

    if report.negotiation_stance:
        print(f"\n{'─' * 50}")
        print("🎯 谈判立场")
        print(f"{'─' * 50}")
        print(f"  {report.negotiation_stance}")

    if report.counterarguments:
        print(f"\n{'─' * 50}")
        print("🗣️ 谈判博弈记录 (多轮反制话术)")
        print(f"{'─' * 50}")
        for ca in report.counterarguments:
            print(f"\n  --- 第 {ca['round']} 轮 ---")
            print(f"  对方态度: {ca['opponent_stance'][:120]}...")
            print(f"  对方反对: {ca['opponent_counter'][:120]}...")
            print(f"  我方反制: {ca['our_rebuttal'][:120]}...")
            print(f"  妥协底线: {ca['fallback'][:120]}...")

    print("\n" + "=" * 70)

# ═══════════════════════════════════════════════════════════
# 7. 启动
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    # 运行合同审查 + 谈判模拟
    report = run_contract_review(
        contract_text=SAMPLE_CONTRACT,
        enable_negotiation=True,
        negotiation_rounds=3
    )
    print_report(report)
