import re
import sympy
import numpy as np
from sympy.parsing.latex import parse_latex


# =====================================================================
# 1. AST级语法树截断与智能评价核心
# =====================================================================
def safe_evaluate_deltas(expr):
    """
    遍历 AST，只对包含 KroneckerDelta 的 Sum 对象调用 doit()
    且若嵌套，提前进行项的展开，防止连带导致常规复杂无穷级数陷入死循环。
    """
    if not expr.has(sympy.Sum):
        return expr
    replacements = {}
    for sub_expr in expr.find(sympy.Sum):
        if sub_expr.has(sympy.KroneckerDelta):
            # 将求和号内部拆项 (A + B)*C -> A*C + B*C
            expanded_func = sympy.expand(sub_expr.function)
            terms = sympy.Add.make_args(expanded_func)
            
            new_expr = 0
            for t in terms:
                # 重新包装为单项 Sum
                single_sum = sympy.Sum(t, *sub_expr.limits)
                if t.has(sympy.KroneckerDelta):
                    # 只有真正含有 KroneckerDelta 的项才执行崩塌
                    new_expr += single_sum.doit()
                else:
                    # 保留原样
                    new_expr += single_sum
                    
            replacements[sub_expr] = new_expr
            
    return expr.xreplace(replacements)


def truncate_sums_ast(expr, terms=4):
    """将无穷级数安全截断为前 4 项用于容错的结构近似对比"""
    if not expr.has(sympy.Sum):
        return expr
    replacements = {}
    for sub_expr in expr.find(sympy.Sum):
        if len(sub_expr.limits) >= 1:
            limit = sub_expr.limits[0]
            if limit[2] == sympy.oo:
                s_val = int(limit[1]) if limit[1].is_number else 1
                finite_sum = sum(sub_expr.function.subs(limit[0], i) for i in range(s_val, s_val + terms))
                replacements[sub_expr] = finite_sum
    return expr.xreplace(replacements)


def numeric_reward(expr_pred, expr_true, n_samples=25) -> float:
    """终极退路：代入数值随机打分。只给予布尔化的满分或零分，防止模型进行 Reward Hacking"""
    if expr_pred is None or expr_true is None:
        return 0.0
        
    xs = np.random.uniform(0.1, 0.9, n_samples)
    ts = np.random.uniform(0.001, 0.5, n_samples)
    
    try:
        x_sym = sympy.Symbol('x')
        t_sym = sympy.Symbol('t')
        vars_list = [x_sym, t_sym]
        
        # 使用 lambdify 可以达到 numpy 极速批量计算
        func_pred = sympy.lambdify(vars_list, expr_pred, modules=['numpy', 'math'])
        func_true = sympy.lambdify(vars_list, expr_true, modules=['numpy', 'math'])
        
        v1 = func_pred(xs, ts)
        v2 = func_true(xs, ts)
        
        if np.isscalar(v1): v1 = np.ones_like(xs) * v1
        if np.isscalar(v2): v2 = np.ones_like(xs) * v2
        
        abs_err = np.abs(v1 - v2)
        rel_err = abs_err / (np.abs(v2) + 1e-6)
        max_rel_err = np.max(rel_err)
        
        if np.isnan(max_rel_err) or np.isinf(max_rel_err):
            return 0.0
            
        if max_rel_err < 0.01:
            return 1.0
        elif max_rel_err < 0.2:
            return 1.0 - 5 * max_rel_err
        else:
            return 0.0
    except Exception:
        return 0.0


def evaluate_pde(pred_str: str, ref_str: str) -> float:
    try:
        def preprocess_latex_safe(expr_str: str) -> str:
            if not expr_str:
                return ""
            
            expr_str = re.sub(r'\\left|\\right|\\text\{.*?\}|\\mathrm\{.*?\}|\\,|\\;|\\!|\\quad|\\qquad', '', expr_str)
            
            expr_str = expr_str.replace('[', '(').replace(']', ')')
            
            expr_str = re.sub(r'\\delta_\{([a-zA-Z0-9]+)\s*,\s*([a-zA-Z0-9]+)\}', r'\\Xi(\1,\2)', expr_str)
            
            # 处理紧挨着的圆括号: )( -> ) \cdot (
            expr_str = re.sub(r'\)\s*(?=\()', r') \\cdot ', expr_str)
            
            # 处理右圆括号紧接函数: )\sin -> ) \cdot \sin
            expr_str = re.sub(r'\)\s*(?=\\sin|\\cos|\\exp|\\sum|e\^|\\pi)', r') \\cdot ', expr_str)
            
            # 处理变量/常数紧接函数或左括号 (解决 \pi(x+t) 崩溃问题)
            # 使用负向后行断言排除 \cdot 中的 t：(?<!\\cdo) 确保 t 不是 \cdot 的一部分
            expr_str = re.sub(r'(?<!\\cdo)([xt]|\\pi)\s*(?=\\sin|\\cos|\\exp|\\sum|e\^|\()', r'\1 \\cdot ', expr_str)
            
            # 处理自然底数 e 的隐式乘法: e^{-t}\sin -> e^{-t} \cdot \sin
            expr_str = re.sub(r'(e\^\{[^}]+\})\s*(?=\\sin|\\cos|\\sum|[xt]|\\pi|\()', r'\1 \\cdot ', expr_str)
            
            # 处理数字紧接左括号: 2( -> 2 \cdot (
            expr_str = re.sub(r'(\d)\s*(?=\()', r'\1 \\cdot ', expr_str)
            
            # 消除可能产生的重复 \cdot
            expr_str = re.sub(r'\\cdot\s*\\cdot', r'\\cdot', expr_str)
            
            return expr_str

        pred_clean = preprocess_latex_safe(pred_str)
        ref_clean = preprocess_latex_safe(ref_str)
        
        expr_pred = parse_latex(pred_clean)
        expr_ref = parse_latex(ref_clean)
        
        expr_pred = expr_pred.subs(sympy.Symbol('pi'), sympy.pi).subs(sympy.Symbol('e'), sympy.E)
        expr_ref = expr_ref.subs(sympy.Symbol('pi'), sympy.pi).subs(sympy.Symbol('e'), sympy.E)

        # 替换占位符 -> \delta
        Xi_func = sympy.Function('Xi')
        if expr_pred.has(Xi_func):
            expr_pred = expr_pred.replace(Xi_func, sympy.KroneckerDelta)
        if expr_ref.has(Xi_func):
            expr_ref = expr_ref.replace(Xi_func, sympy.KroneckerDelta)
            
        # 第一阶段：智能安全坍缩（只计算有 delta 的项，防止死循环卡死）
        expr_pred = safe_evaluate_deltas(expr_pred)
        expr_ref = safe_evaluate_deltas(expr_ref)
        
        # 第二阶段：如果仍然有未知的连续级数，将其 AST 截断为前四项以进行容错代数近似
        trunc_pred = truncate_sums_ast(expr_pred)
        trunc_ref = truncate_sums_ast(expr_ref)
        
        
        # 第三阶段：符号完全化简验证
        diff = sympy.simplify(sympy.trigsimp(trunc_pred) - sympy.trigsimp(trunc_ref))
        if diff == 0:
            return 1.0
            
        # 第四阶段：符号化简失败时，退而求其次进行代数代入验证
        score = numeric_reward(trunc_pred, trunc_ref, n_samples=25)
        
        if score == 1.0:
            return 1.0
        return score
        
    except Exception as e:
        return 0.0

if __name__ == '__main__':
    import sys
    import json
    try:
        data = json.loads(sys.stdin.read())
        score = evaluate_pde(data["pred"], data["ref"])
        print(score)
    except Exception:
        print(0.0)