<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.18.0-Zürich" hasScaleBasedVisibilityFlag="0" minScale="1e+8" maxScale="0" styleCategories="AllStyleCategories">
  <flags>
    <Identifiable>1</Identifiable>
    <Removable>1</Removable>
    <Searchable>1</Searchable>
    <Private>0</Private>
  </flags>
  <temporal fetchMode="0" mode="0" enabled="0">
    <fixedRange>
      <start></start>
      <end></end>
    </fixedRange>
  </temporal>
  <customproperties>
    <property value="false" key="WMSBackgroundLayer"/>
    <property value="false" key="WMSPublishDataSourceUrl"/>
    <property value="0" key="embeddedWidgets/count"/>
    <property value="Value" key="identify/format"/>
  </customproperties>
  <pipe>
    <provider>
      <resampling zoomedOutResamplingMethod="nearestNeighbour" maxOversampling="2" zoomedInResamplingMethod="nearestNeighbour" enabled="false"/>
    </provider>
    <rasterrenderer nodataColor="" classificationMax="11" opacity="1" type="singlebandpseudocolor" alphaBand="-1" band="1" classificationMin="0">
      <rasterTransparency/>
      <minMaxOrigin>
        <limits>None</limits>
        <extent>WholeRaster</extent>
        <statAccuracy>Estimated</statAccuracy>
        <cumulativeCutLower>0.02</cumulativeCutLower>
        <cumulativeCutUpper>0.98</cumulativeCutUpper>
        <stdDevFactor>2</stdDevFactor>
      </minMaxOrigin>
      <rastershader>
        <colorrampshader minimumValue="0" labelPrecision="0" clip="0" colorRampType="DISCRETE" maximumValue="11" classificationMode="1">
          <colorramp name="[source]" type="gradient">
            <Option type="Map">
              <Option name="color1" value="210,180,140,255" type="QString"/>
              <Option name="color2" value="255,165,0,255" type="QString"/>
              <Option name="discrete" value="0" type="QString"/>
              <Option name="rampType" value="gradient" type="QString"/>
              <Option name="stops" value="0.0909091;0,0,0,255:0.181818;124,79,0,255:0.272727;124,252,0,255:0.363636;255,0,0,255:0.454545;228,249,154,255:0.545455;211,211,211,255:0.636364;255,215,0,255:0.818182;255,0,255,255:0.909091;60,179,113,255" type="QString"/>
            </Option>
            <prop k="color1" v="210,180,140,255"/>
            <prop k="color2" v="255,165,0,255"/>
            <prop k="discrete" v="0"/>
            <prop k="rampType" v="gradient"/>
            <prop k="stops" v="0.0909091;0,0,0,255:0.181818;124,79,0,255:0.272727;124,252,0,255:0.363636;255,0,0,255:0.454545;228,249,154,255:0.545455;211,211,211,255:0.636364;255,215,0,255:0.818182;255,0,255,255:0.909091;60,179,113,255"/>
          </colorramp>
          <item value="0" label="&lt;= 0" color="#d2b48c" alpha="255"/>
          <item value="10" label="ALGAE" color="#BF7F3F" alpha="255"/>
          <item value="11" label="MAERL" color="#CAA2A9" alpha="255"/>
          <item value="12" label="URCHIN" color="#868509" alpha="255"/>
          <item value="13" label="BEACHCAST" color="#645210" alpha="255"/>
          <item value="14" label="ANGIO" color="#A7FD67" alpha="255"/>
          <item value="15" label="WOOD" color="#F1DEC9" alpha="255"/>
          <item value="16" label="GRASS" color="#5E7403" alpha="255"/>
          <item value="17" label="ROCK" color="#B2B2B2" alpha="255"/>
          <item value="18" label="SEDIMENT" color="#C9B9AB" alpha="255"/>
          <item value="19" label="ANTHRO" color="#037AC9" alpha="255"/>
          <item value="20" label="UNCERTAIN" color="#111111" alpha="255"/>
          <item value="99" label="DEEP" color="#14436A" alpha="255"/>
          <item value="1010" label="BROWN" color="#996633" alpha="255"/>
          <item value="1011" label="GREEN" color="#00CC00" alpha="255"/>
          <item value="1012" label="RED" color="#CF4D50" alpha="255"/>
          <item value="1013" label="TURF" color="#779A7F" alpha="255"/>
          <item value="1110" label="MAERL" color="#CAA2A9" alpha="255"/>
          <item value="1210" label="URCHIN" color="#868509" alpha="255"/>
          <item value="1310" label="BEACHCAST_BROWN" color="#44302E" alpha="255"/>
          <item value="1311" label="BEACHCAST_ANGIO" color="#5B6112" alpha="255"/>
          <item value="1410" label="ANGIO" color="#A7FD67" alpha="255"/>
          <item value="1510" label="WOOD" color="#F1DEC9" alpha="255"/>
          <item value="1610" label="GRASS" color="#5E7403" alpha="255"/>
          <item value="1710" label="BOULDER" color="#969696" alpha="255"/>
          <item value="1711" label="COBBLE" color="#C0C0C0" alpha="255"/>
          <item value="1712" label="GRAVEL" color="#DDDDDD" alpha="255"/>
          <item value="1810" label="SAND" color="#D5F8E2" alpha="255"/>
          <item value="1811" label="MUD" color="#A28870" alpha="255"/>
          <item value="1910" label="ANTHRO" color="#037AC9" alpha="255"/>
          <item value="2020" label="UNCERTAIN" color="#111111" alpha="255"/>
          <item value="9999" label="DEEP" color="#14436A" alpha="255"/>
          <item value="101010" label="ALAES" color="#5C5255" alpha="255"/>
          <item value="101011" label="CHOFI" color="#776353" alpha="255"/>
          <item value="101012" label="DESVI" color="#B59C88" alpha="255"/>
          <item value="101013" label="LAMHY" color="#156069" alpha="255"/>
          <item value="101014" label="LAMDI" color="#156069" alpha="255"/>
          <item value="101015" label="PELCA" color="#C8A05F" alpha="255"/>
          <item value="101016" label="SACLA" color="#820041" alpha="255"/>
          <item value="101017" label="FUCSE" color="#D0C78D" alpha="255"/>
          <item value="101018" label="ASCNO" color="#EED859" alpha="255"/>
          <item value="101019" label="FUCSP" color="#A8875D" alpha="255"/>
          <item value="101020" label="FUCVE" color="#E6CA74" alpha="255"/>
          <item value="101021" label="HALSI" color="#9CA004" alpha="255"/>
          <item value="101022" label="MACROMIX" color="#B2B497" alpha="255"/>
          <item value="101110" label="CLARU" color="#00FF99" alpha="255"/>  
          <item value="101111" label="GREENROCK" color="#969696" alpha="255"/> 
          <item value="101112" label="PRASP" color="#969696" alpha="255"/>   
          <item value="101113" label="ULVIN" color="#00FF99" alpha="255"/> 
          <item value="101210" label="PORUM" color="#C796A6" alpha="255"/>
          <item value="101211" label="CHOCR" color="#B03032" alpha="255"/>
          <item value="101212" label="FURLU" color="#FFE47B" alpha="255"/>
          <item value="101213" label="HILRU" color="#969696" alpha="255"/>
          <item value="101214" label="PALPA" color="#6B3356" alpha="255"/>
          <item value="101215" label="VERLA" color="#47223E" alpha="255"/>
          <item value="101310" label="TURF" color="#779A7F" alpha="255"/>
          <item value="131010" label="BEACHCAST_BROWN" color="#44302E" alpha="255"/>
          <item value="131110" label="BEACHCAST_ANGIO" color="#5B6112" alpha="255"/>
          <item value="141010" label="ZOSMA" color="#A7FD67" alpha="255"/>
          <item value="151010" label="WOOD" color="#F1DEC9" alpha="255"/>
          <item value="161010" label="GRASS" color="#5E7403" alpha="255"/>
          <item value="171010" label="BOULDER" color="#969696" alpha="255"/>
          <item value="171012" label="BOULDER_RUR" color="#969696" alpha="255"/>
          <item value="171012" label="BOULDER_LAV" color="#969696" alpha="255"/>
          <item value="171112" label="COBBLE" color="#C0C0C0" alpha="255"/>
          <item value="171210" label="GRAVEL" color="#DDDDDD" alpha="255"/>
          <item value="181010" label="SAND" color="#ACF5D5" alpha="255"/>
          <item value="181110" label="MUD" color="#A28870" alpha="255"/>
          <item value="191010" label="ANTHRO" color="#037AC9" alpha="255"/>
          <item value="202020" label="UNCERTAIN" color="#111111" alpha="255"/>
          <item value="999999" label="DEEP" color="#14436A" alpha="255"/>
          <rampLegendSettings prefix="" suffix="" maximumLabel="" minimumLabel="" orientation="2" direction="0">
            <numericFormat id="basic">
              <Option type="Map">
                <Option name="decimal_separator" value="" type="QChar"/>
                <Option name="decimals" value="6" type="int"/>
                <Option name="rounding_type" value="0" type="int"/>
                <Option name="show_plus" value="false" type="bool"/>
                <Option name="show_thousand_separator" value="true" type="bool"/>
                <Option name="show_trailing_zeros" value="false" type="bool"/>
                <Option name="thousand_separator" value="" type="QChar"/>
              </Option>
            </numericFormat>
          </rampLegendSettings>
        </colorrampshader>
      </rastershader>
    </rasterrenderer>
    <brightnesscontrast brightness="0" gamma="1" contrast="0"/>
    <huesaturation saturation="0" colorizeOn="0" colorizeRed="255" colorizeGreen="128" colorizeBlue="128" grayscaleMode="0" colorizeStrength="100"/>
    <rasterresampler maxOversampling="2"/>
    <resamplingStage>resamplingFilter</resamplingStage>
  </pipe>
  <blendMode>0</blendMode>
</qgis>
