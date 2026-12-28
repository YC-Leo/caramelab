
    const evidence=()=>document.querySelectorAll('#evidence details.evidence');
    document.getElementById('open-all').addEventListener('click',()=>evidence().forEach(x=>x.open=true));
    document.getElementById('close-all').addEventListener('click',()=>evidence().forEach(x=>x.open=false));
    function reveal(){const id=location.hash.slice(1);if(!/^(e[0-9]+|table-[a-z0-9_]+)$/.test(id))return;const el=document.getElementById(id);if(el&&el.tagName==='DETAILS'){el.open=true;for(let p=el.parentElement;p;p=p.parentElement){if(p.tagName==='DETAILS')p.open=true;}el.scrollIntoView({block:'start'});}}
    window.addEventListener('hashchange',reveal);reveal();
    