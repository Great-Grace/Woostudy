-- GitHub식 수식 문법을 Pandoc 수식으로 바꾼다.
-- 노트 원본은 GitHub 렌더링 규칙(README의 작성 규칙)을 그대로 따르므로,
-- 사이트 빌드 때만 이 필터로 변환한다.

-- ```math 코드 블록 -> 디스플레이 수식
function CodeBlock(el)
  if el.classes:includes('math') then
    return pandoc.Para({ pandoc.Math('DisplayMath', el.text) })
  end
end

-- $`...`$ 가 수식으로 읽혔을 때 남는 백틱 제거
function Math(el)
  local inner = el.text:match('^`(.*)`$')
  if inner then
    el.text = inner
    return el
  end
end

-- front matter의 title과 같은 첫 # 제목은 사이트에서 빼서 제목이 두 번 나오지 않게 한다
-- (GitHub에서는 # 제목이 그대로 보인다)
function Pandoc(doc)
  local first = doc.blocks[1]
  if doc.meta.title and first and first.t == 'Header' and first.level == 1
    and pandoc.utils.stringify(first) == pandoc.utils.stringify(doc.meta.title) then
    doc.blocks:remove(1)
    return doc
  end
end

-- $`...`$ 가 "$" + 코드 + "$" 로 쪼개졌을 때 인라인 수식으로 합치기
function Inlines(inlines)
  local out = pandoc.Inlines({})
  local i = 1
  while i <= #inlines do
    local a, b, c = inlines[i], inlines[i + 1], inlines[i + 2]
    if a and b and c
      and a.t == 'Str' and b.t == 'Code' and c.t == 'Str'
      and a.text:sub(-1) == '$' and c.text:sub(1, 1) == '$' then
      if #a.text > 1 then out:insert(pandoc.Str(a.text:sub(1, -2))) end
      out:insert(pandoc.Math('InlineMath', b.text))
      if #c.text > 1 then out:insert(pandoc.Str(c.text:sub(2))) end
      i = i + 3
    else
      out:insert(a)
      i = i + 1
    end
  end
  return out
end
